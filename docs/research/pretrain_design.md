\documentclass[11pt]{article}

\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{enumitem}
\usepackage{listings}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}

\definecolor{codebg}{gray}{0.96}
\lstset{
  basicstyle=\ttfamily\small,
  columns=fullflexible,
  keepspaces=true,
  breaklines=true,
  backgroundcolor=\color{codebg},
  frame=none,
  xleftmargin=0.5em,
  showstringspaces=false,
  aboveskip=0.6em,
  belowskip=0.6em,
}
\newcommand{\co}[1]{\lstinline|#1|}

\titleformat{\section}{\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.6em}{}

\title{\textbf{Surface-Conditioned Atomic Pretraining}\\[2pt]
\large Design and Implementation Specification}
\author{Epitope-Prediction Project --- Pretraining Stage}
\date{2026-11-09}

\begin{document}
\maketitle

\begin{abstract}
\noindent
This document specifies the \textbf{self-supervised pretraining stage} for the
antibody-epitope-prediction project. The goal is to pretrain an atomic-structure
encoder that has internalized the geometry and chemistry of a protein's molecular
surface, so that its per-residue features improve downstream antibody-specific
epitope prediction. The document has two halves. Part~A documents the
\emph{existing supervised code} as a \textbf{read-only API}: the implementation
agent must call into it but must \textbf{never edit it}. Part~B specifies the
\emph{pretraining code we are responsible for}: the input/output contract, the
file layout, the full mathematical definition of every objective, the
implementation order, and the test plan. A strict boundary separates the two:
pretraining consumes the released dataset through the team's \texttt{ReleaseReader}
and hands back exactly one artifact --- a per-residue feature matrix that slots
into the supervised model's fusion layer.
\end{abstract}

\tableofcontents

\section{Scope, boundary, and the one contract}

\paragraph{What we own.} Only the pretraining package (Part~B) and a
feature-export function. Nothing else.

\paragraph{What we must not edit.} The entire supervised overlay
(\co{overlay/src/models/*}, the trainer, the metrics, the data-export script) and
the main-repository reader. These are documented in Part~A so the implementation
agent knows \emph{what exists} and \emph{what to call}, not so it can change them.
The supervised code is not yet committed to the GitHub repository; treat the copy
in the connected folder as the authoritative read-only source.

\paragraph{The only coupling.} Pretraining touches the supervised side through
exactly two surfaces:
\begin{itemize}[leftmargin=1.4em,itemsep=2pt]
  \item \textbf{In:} the team's \co{ReleaseReader} (read-only), to stream the
  released atomic graphs.
  \item \textbf{Out:} a single \texttt{float32} array $F \in \mathbb{R}^{R \times D}$
  (per-residue structural features) that satisfies the precondition of the
  supervised fusion layer (\S\ref{sec:fusion}).
\end{itemize}
Everything else we write is new files in our own package; zero edits propagate
into their code.

\section*{Part A --- The existing supervised code (READ ONLY)}
\addcontentsline{toc}{section}{Part A --- The existing supervised code (READ ONLY)}

\section{Supervised folder layout and per-file responsibility}

\begin{lstlisting}
overlay/
  src/
    models/
      interaction_numpy.py   # Auditable NumPy head (frozen features). Verified gradients.
      interaction_head.py    # Torch integration layer. THE fusion slot we fill.
    evaluation/
      interaction_metrics.py # AP / F1 / MCC, pooled+macro, threshold, swap diagnostic.
  scripts/
    prepare_interaction_data.py # Export per-residue ESM2 + masks via ReleaseReader.
    train_interaction.py        # CPU NumPy trainer; consumes the exported .npz.
    synthetic_probe.py          # Artificial paired-antigen sanity experiment.
    plot_interaction_results.py # Learning/PR plots (not needed by us).
  tests/
    test_reference.py           # 14 numerical/scientific/interface checks.
# Main repository (NOT in overlay), used read-only by us and by prepare_interaction_data.py:
#   src/data/packaging/reader.py  -> class ReleaseReader
\end{lstlisting}

\noindent
The single most important fact for us: the supervised model consumes
\textbf{per-residue feature rows}. It has \emph{no} surface input at inference.
Therefore our deliverable is a per-residue feature matrix, and the encoder we keep
from pretraining is the \emph{atomic} encoder (see \S\ref{sec:designa}).

\section{Supervised API we may call}

Signatures are reproduced verbatim from the source. Do not re-implement these;
call them or satisfy their contracts.

\subsection{\texttt{interaction\_head.py} --- the Torch fusion slot}
\label{sec:fusion}

This is the integration point. The fusion layer already accepts an optional
per-residue structural (``GNN'') feature stream; \textbf{our output is exactly that
stream.}

\begin{lstlisting}
class Fusion(nn.Module):
    def __init__(self, plm_dim=1280, gnn_dim=None, hidden=128): ...
    def forward(self, plm, gnn=None) -> Tensor:        # [n, hidden]
        # plm : [n, 1280]  frozen ESM2 per-residue rows
        # gnn : [n, gnn_dim] OUR features; REQUIRES gnn.shape[0] == plm.shape[0]
        # x = plm_proj(plm) + sigmoid(gate) * gnn_proj(gnn); returns LayerNorm(x)

class InteractionHead(nn.Module):
    def __init__(self, plm_dim=1280, gnn_dim=None, hidden=128, temperature=1.): ...
    def forward(self, ab_plm, ag_plm, ab_gnn=None, ag_gnn=None) -> dict:
        # returns {'contact_logits': s [n_ab, n_ag], 'epitope_logits': e [n_ag]}

def joint_loss(output, y_contact, y_epi, contact_mask, epi_mask, lam=1.) -> Tensor
\end{lstlisting}

\noindent
\textbf{Contract we must satisfy:} supply \co{ag_gnn} (and optionally \co{ab_gnn})
as a tensor of shape $[R, D]$ with $D = \texttt{gnn\_dim}$, rows aligned to the
same residue order as \co{ag_plm}. That alignment is proved in \S\ref{sec:align}.

\subsection{\texttt{interaction\_numpy.py} --- the NumPy reference head}

The NumPy head treats any concatenated structural features as \emph{frozen}
inputs, so an alternative, backprop-free integration is to concatenate our $[R,D]$
onto the $[R,1280]$ ESM2 matrix before calling \co{forward}.

\begin{lstlisting}
def aggregate(logits, temperature=1.0) -> e:
    # logits [n_ab, n_ag] -> e [n_ag];  e = tau*(logsumexp(logits/tau, axis=0) - log(n_ab))

class InteractionHead:
    def __init__(self, ab_dim, ag_dim, hidden=32, mode='bilinear', seed=0, temperature=1.): ...
    def forward(self, a, g) -> (s, e, cache)   # a [n_ab, ab_dim], g [n_ag, ag_dim]
    def backward(self, ds, cache) -> grad_dict
    def save(self, path); @classmethod load(cls, path)

def masked_bce(logits, targets, mask) -> (loss, grad)          # equally weighted over mask
def joint_loss(s, e, y_contact, y_epi, contact_mask, epi_mask, temperature=1., lam=1.)
class Adam:  def step(self, p, grad)                           # global-norm clip to 5
\end{lstlisting}

\subsection{\texttt{prepare\_interaction\_data.py} --- defines the residue order}

We do not run this for pretraining, but its \co{gather} function \textbf{defines the
canonical residue order} our features must match.

\begin{lstlisting}
def gather(metadata, index, reader) -> (features, signature):
    # features : [R, 1280] ESM2 rows, built by iterating metadata['residues'] IN ORDER,
    #            taking embeddings[chain_id][sequence_index] for each residue.
    # => row k corresponds to metadata['residues'][k].  THIS is the order we must reproduce.

def build_masks(labels, n_ab, n_ag) -> (y, epi, cm, em)   # contact/epitope labels + strict masks
\end{lstlisting}

\subsection{\texttt{ReleaseReader} (main repo) --- how we read data}

Used exactly as \co{prepare_interaction_data.py} uses it, via \co{PYTHONPATH=src}.

\begin{lstlisting}
with ReleaseReader(release_root) as reader:
    obj = reader.read_artifact(reference)   # reference = {'shard','member','sha256'};
                                            # verifies checksum, returns NPZ dict or parsed JSON
    ex  = reader.load_example(record)       # convenience bundle for a manifest record
\end{lstlisting}

\subsection{\texttt{interaction\_metrics.py} and \texttt{train\_interaction.py}}

Documented for completeness; \textbf{we do not call these.} They evaluate and train
the supervised head (\co{binary_metrics}, \co{summary}, \co{choose_threshold},
\co{swap_diagnostic}; \co{check_data}, \co{train}, \co{paired_panel}). We only
guarantee that our exported features are valid inputs to the head these consume.

\section*{Part B --- The pretraining we build}
\addcontentsline{toc}{section}{Part B --- The pretraining we build}

\section{The input/output contract}

\subsection{Inputs we read (read-only)}

Pretraining is \textbf{structure-only} and \textbf{label-free}. From the dataset
\texttt{triad/atomic-epitope-structures} we read only the unlabeled
\texttt{pdb\_redo} component (294{,}801 chain graphs; splits
train/validation/test are provided and already MMseqs2-screened against the
supervised test set --- we use them as given and never touch \texttt{test}).

\begin{lstlisting}
# Manifest (which graphs, which split):
manifests/pdb_redo.jsonl : {chain_id, split, status, artifacts:{graph, metadata}}

# Atomic graph NPZ (one per chain):
positions[N,3] f32   atomic_numbers[N] i16   atom_names[N] U   atom_to_residue[N] i32
formal_charge[N] i8  aromatic[N] bool        experimental_b_factor[N] f32  occupancy[N] f32
edge_index[2,E] i32  edge_type[E] i8 (0 covalent,1 spatial)   bond_order[E] f32
edge_origin[E] i8    edge_distance[E] f32    heavy_complete[R] bool  backbone_complete[R] bool
polymer_break_pairs[2,B] i32
# NOTE: pdb_redo graphs carry NO SASA and NO surface. We generate the surface ourselves.

# Metadata JSON (residue identity + canonical order):
residues[] : {chain_id, sequence_index, one_letter_code, completeness}   # order == residue index
chains[]   : {sequence, sequence_id}
\end{lstlisting}

\noindent
We do \emph{not} read labels, ESM2 embeddings, CDR, augmentation, or any
\texttt{sabdab2} data during pretraining.

\subsection{Output we produce}

\begin{enumerate}[leftmargin=1.4em,itemsep=2pt]
  \item A pretrained checkpoint under our own \co{runs/pretrain-*/}: \co{model.pt}
  (state dict) $+$ \co{config.json} $+$ \co{inputs.sha256}. Never written into the
  supervised folders.
  \item The contract function
  \begin{lstlisting}
export.residue_features(ckpt_dir, graph_npz, metadata) -> Tensor[R, D]  # float32
  \end{lstlisting}
  Rows are in \co{metadata['residues']} order; $D = \texttt{feature\_dim}$ (recorded
  in \co{config.json}, so the downstream caller sets \co{gnn_dim = D}). Works for
  any chain-set (antibody or antigen). This $[R,D]$ array is the whole handoff.
\end{enumerate}

\section{Design (a): keep the atomic encoder}
\label{sec:designa}

Because the supervised head is residue-based and has no surface input, the
\textbf{keeper is the atomic encoder}, exported as per-residue features. The
surface encoder, the vector quantizer, and the decoder are a \textbf{pretraining-only
scaffold} whose sole purpose is to force the atomic encoder to embed, in each local
atomic region, the geometry and chemistry of the surface that region generates. At
export time the scaffold is discarded; only the atomic encoder runs.

\section{Pretraining file API}

\begin{lstlisting}
overlay/src/pretrain/
  config.py            # PretrainConfig, SurfaceConfig  (frozen dataclasses; ALL constants here)
  data/
    reader.py          # adapter over ReleaseReader -> iterate pdb_redo graphs
    graph.py           # AtomicGraph: validated typed load of one graph NPZ + metadata
    dataset.py         # IterableDataset streaming one split, shard by shard
    collate.py         # pack variable-N graphs into one batch (segment offsets; no PyG)
  surface/
    generate.py        # atoms -> Surface(points, normals, curvature, point_to_atom)
    chemistry.py       # per-point H-bond donor/acceptor + hydropathy
    patches.py         # FPS + KNN + Morton ordering -> Patches
    correspond.py      # exact atom-region <-> patch map (the free supervision)
  encoders/
    geometry.py        # SE(3)-invariant relative descriptors + local frames
    atomic.py          # AtomicEncoder (KEEPER): graph -> per-atom -> per-residue
    surface.py         # SurfaceEncoder (scaffold): point net + SurfFormer -> per-patch
  objectives/
    masking.py         # overlap-aware patch masking (ratio delta)
    vq.py              # VectorQuantizer (straight-through) -> discrete surface codes
    contrastive.py     # Objective A: local cross-modal InfoNCE
    reconstruct.py     # Objective B: atom-conditioned masked decoder (code+geom+chem)
    losses.py          # weighted total + per-term logging
  model.py             # DualEncoderPretrainer.forward(batch) -> loss dict
  train.py             # loop: AMP, grad-clip, ckpt, deterministic resume
  export.py            # residue_features(...) -- THE contract function

overlay/scripts/
  prepare_pretrain_surfaces.py  # precompute+cache surfaces for pdb_redo shards
  pretrain_surface.py           # CLI; --out must not exist (anti-overwrite rule)
  probe_pretrain.py             # synthetic analytic probe

tests/
  test_pretrain_data.py  test_pretrain_surface.py  test_pretrain_encoders.py
  test_pretrain_objectives.py  test_pretrain_export.py  test_pretrain_pipeline.py
\end{lstlisting}

\section{Notation}

\begin{tabular}{@{}ll@{}}
\toprule
Symbol & Meaning \\
\midrule
$\{x_i^a\}_{i=1}^{N}$ & atom coordinates in $\mathbb{R}^3$ \\
$t_i^a$ & atom chemical/type features (number, charge, aromatic, \dots) \\
$\{(x_j^s, n_j^s)\}_{j=1}^{P}$ & surface points and unit normals \\
$R$ & number of residues; $k$ indexes a residue \\
$M$ & number of surface patches; $m$ indexes a patch \\
$c_m$ & center (centroid) of patch $m$ \\
$h_i \in \mathbb{R}^{D}$ & atomic encoder output for atom $i$ \\
$r_k \in \mathbb{R}^{D}$ & per-residue pooled atomic feature \\
$\rho_m \in \mathbb{R}^{D}$ & per-patch atomic \emph{region} feature \\
$h_m^p \in \mathbb{R}^{D}$ & surface encoder output for patch $m$ \\
$\tau$ & InfoNCE temperature \\
$\delta$ & patch mask ratio \\
$\Omega$ & set of masked patches, $|\Omega| = \delta M$ \\
$E=\{e_1,\dots,e_K\}$ & VQ codebook, $e_\kappa \in \mathbb{R}^{d_c}$ \\
$\lambda_1,\lambda_2,\lambda_{\mathrm{vq}}$ & loss weights \\
\bottomrule
\end{tabular}

\section{Mathematics of the pretraining objective}

Everything below is written so a human can verify each term independently.

\subsection{Surface generation (from atoms only)}

\texttt{pdb\_redo} ships no surface, so we build one in the dMaSIF / SurfBind style.
Define a smooth signed-distance function over atom centers with bandwidth $\sigma$:
\begin{equation}
\Phi(x) \;=\; -\sigma \,\log \sum_{i=1}^{N} \exp\!\left(-\frac{\lVert x - x_i^a \rVert}{\sigma}\right),
\qquad n(x) \;=\; \frac{\nabla_x \Phi(x)}{\lVert \nabla_x \Phi(x) \rVert}.
\end{equation}
Candidate points are sampled around each atom (vdW radius $+$ probe radius) and
projected onto the level set $\Phi = \ell_0$ by fixed-point steps
\begin{equation}
x \;\leftarrow\; x - \big(\Phi(x) - \ell_0\big)\,\frac{\nabla_x \Phi(x)}{\lVert \nabla_x \Phi(x)\rVert^{2}} .
\end{equation}
Interior and duplicate points (within \co{dedup_radius}) are removed. The normal at
a surviving point is $n_j^s = n(x_j^s)$. Curvature $\kappa_j$ is estimated from the
local variation of normals in a neighborhood $\mathcal{N}(j)$:
\begin{equation}
\kappa_j \;=\; \frac{1}{|\mathcal{N}(j)|}\sum_{j'\in \mathcal{N}(j)}
\big(1 - n_j^s \cdot n_{j'}^s\big).
\end{equation}
Each point records \co{point_to_atom}$(j) = \arg\min_i \lVert x_j^s - x_i^a\rVert$.

\subsection{Surface chemistry (per point)}

For each point $x_j^s$ with nearest atom $a = \texttt{point\_to\_atom}(j)$ and its
residue $k(a)$ (via \co{atom_to_residue}):
\begin{align}
\text{hydropathy: } & H_j = \mathrm{KD}\big(\texttt{one\_letter\_code}[k(a)]\big)\ \text{normalized to } [-1,1], \\
\text{H-bond: } & B_j = s_a \,\exp\!\left(-\frac{\theta_{aj}^2}{2\gamma^2}\right),\quad
s_a=\begin{cases} +1 & a \text{ donor (N--H)} \\ -1 & a \text{ acceptor (O/N lone pair)} \\ 0 & \text{nonpolar} \end{cases}
\end{align}
where $\theta_{aj}$ is the angle between the polar atom's bonding direction and
$x_j^s - x_a$. The per-point chemistry vector is $c_j = (H_j, B_j) \in \mathbb{R}^{C}$
($C=2$; extendable). These are exactly the physicochemical targets SurfBind
reconstructs.

\subsection{Patch partition and correspondence}

Patch centers $\{c_m\}_{m=1}^{M}$ are chosen by farthest-point sampling at
downsample ratio $\rho$; each patch gathers its $K_p$ nearest surface points
(\co{patch_size}), and patches are linearized by a Morton (Z-order) code for
sequence processing. The \textbf{free supervision} is the exact atom region of each
patch:
\begin{equation}
\mathcal{A}_m \;=\; \big\{\, i : \lVert x_i^a - c_m \rVert \le R_{\mathrm{region}} \,\big\}
\qquad (R_{\mathrm{region}} = \text{\texttt{atom\_region\_radius}}).
\end{equation}

\subsection{Encoders}

\paragraph{Atomic encoder (keeper), SE(3)-invariant.}
Initialize $h_i^{0} = \mathrm{Embed}(t_i^a)$. For layers $\ell = 0,\dots,L-1$,
\begin{equation}
h_i^{\ell+1} \;=\; \gamma_\ell\!\Big(h_i^{\ell},\ \textstyle\sum_{j \in \mathcal{N}(i)}
\psi_\ell\big(h_i^{\ell}, h_j^{\ell}, \phi(e_{ij})\big)\Big),
\end{equation}
where edge features $\phi(e_{ij})$ use only \emph{invariant} quantities
(\co{edge_distance}, \co{bond_order}, \co{edge_type}, relative orientation), so the
encoder is invariant to global rotation and translation. Pooling:
\begin{equation}
r_k \;=\; \frac{1}{|\mathcal{R}_k|}\sum_{i \in \mathcal{R}_k} h_i^{L},\ \
\mathcal{R}_k=\{i:\text{\texttt{atom\_to\_residue}}_i=k\};
\qquad
\rho_m \;=\; \frac{1}{|\mathcal{A}_m|}\sum_{i \in \mathcal{A}_m} h_i^{L}.
\end{equation}

\paragraph{Surface encoder (scaffold).}
Following SurfBind: point features via quasi-geodesic convolution, then a SurfFormer
over Morton-ordered patches, yielding patch embeddings $h_m^p \in \mathbb{R}^{D}$.

\subsection{Objective A --- local cross-modal InfoNCE}

With cosine similarity $\mathrm{sim}(u,v)=\dfrac{u\cdot v}{\lVert u\rVert\,\lVert v\rVert}$,
align each surface patch $h_m^p$ with its own atomic region $\rho_m$ against all
other patches in the batch (symmetric):
\begin{equation}
\mathcal{L}_A =
-\frac{1}{2M}\sum_{m=1}^{M}\Bigg[
\log\frac{e^{\mathrm{sim}(h_m^p,\rho_m)/\tau}}{\sum_{m'} e^{\mathrm{sim}(h_m^p,\rho_{m'})/\tau}}
+\log\frac{e^{\mathrm{sim}(\rho_m,h_m^p)/\tau}}{\sum_{m'} e^{\mathrm{sim}(\rho_m,h_{m'}^p)/\tau}}
\Bigg].
\end{equation}
Sanity values: uninformative embeddings give $\mathcal{L}_A=\log M$; perfect
alignment drives $\mathcal{L}_A \to 0$.

\subsection{Vector quantization (discrete surface targets)}

Project each patch latent $z_m = \mathrm{Proj}(h_m^p)\in\mathbb{R}^{d_c}$; quantize to
the nearest codebook vector,
\begin{equation}
\kappa_m^\star = \arg\min_{\kappa} \lVert z_m - e_\kappa \rVert_2, \qquad q_m = e_{\kappa_m^\star},
\end{equation}
with the standard straight-through commitment loss ($\mathrm{sg}$ is stop-gradient,
$\beta$ the commitment weight):
\begin{equation}
\mathcal{L}_{\mathrm{vq}} = \frac{1}{M}\sum_{m=1}^{M}
\Big( \lVert \mathrm{sg}[z_m] - e_{\kappa_m^\star}\rVert_2^2
+ \beta\,\lVert z_m - \mathrm{sg}[e_{\kappa_m^\star}]\rVert_2^2 \Big).
\end{equation}
The indices $\kappa_m^\star$ are the classification targets used in Objective~B.

\subsection{Objective B --- atom-conditioned masked reconstruction}

Mask a fraction $\delta$ of patches: $\Omega$, $|\Omega|=\delta M$. A decoder
$g_\theta$ receives the visible patch embeddings $\{h_m^p : m \notin \Omega\}$ and,
for each masked patch $m\in\Omega$, its \textbf{atomic region embedding} $\rho_m$,
and predicts the code logits $\ell_m\in\mathbb{R}^K$, a point set $\widehat{P}_m$ with
curvature $\widehat{\kappa}_m$, and chemistry $\widehat{c}_m\in\mathbb{R}^{C}$:
\begin{align}
\mathcal{L}_{\mathrm{code}} &= \frac{1}{|\Omega|}\sum_{m\in\Omega}
\mathrm{CrossEntropy}\big(\ell_m,\ \kappa_m^\star\big), \\
\mathcal{L}_{\mathrm{geo}} &= \frac{1}{|\Omega|}\sum_{m\in\Omega}
\Big[\, \mathrm{Chamfer}\big(\widehat{P}_m, P_m\big) + \lVert \widehat{\kappa}_m - \kappa_m\rVert_2^2 \,\Big], \\
\mathcal{L}_{\mathrm{chem}} &= \frac{1}{|\Omega|}\sum_{m\in\Omega}
\lVert \widehat{c}_m - c_m \rVert_2^2, \\
\mathcal{L}_B &= \mathcal{L}_{\mathrm{code}} + \alpha_{\mathrm{geo}}\,\mathcal{L}_{\mathrm{geo}}
+ \alpha_{\mathrm{chem}}\,\mathcal{L}_{\mathrm{chem}},
\end{align}
with the symmetric Chamfer distance
\begin{equation}
\mathrm{Chamfer}(\widehat{P},P)=
\frac{1}{|\widehat{P}|}\sum_{\widehat{p}\in\widehat{P}}\min_{p\in P}\lVert \widehat{p}-p\rVert_2^2
+\frac{1}{|P|}\sum_{p\in P}\min_{\widehat{p}\in\widehat{P}}\lVert p-\widehat{p}\rVert_2^2 .
\end{equation}
Because every term for a masked patch is produced \emph{from its atomic region},
gradients flow back through $\rho_m$ into the atomic encoder: this is the
``atoms~$\rightarrow$~surface'' operator, realized as a loss.

\subsection{Total objective}

\begin{equation}
\boxed{\;\mathcal{L} \;=\; \lambda_1\,\mathcal{L}_A \;+\; \lambda_2\,\mathcal{L}_B \;+\; \lambda_{\mathrm{vq}}\,\mathcal{L}_{\mathrm{vq}}\;}
\end{equation}
Objectives $A$ and $B$ are optimized \textbf{jointly in one step}, not in separate
phases. $A$ is the cheap, collapse-resistant alignment scaffold; $B$ carries the
geometry-and-chemistry signal and is the reason the atomic encoder becomes
surface-aware.

\subsection{Export and the alignment guarantee}
\label{sec:align}

The exported per-residue feature is a small head on the pooled atomic feature:
\begin{equation}
F_k \;=\; \mathrm{ExportHead}(r_k) \in \mathbb{R}^{D}, \qquad k = 0,\dots,R-1,
\quad\text{in } \texttt{residues[]}\text{ order.}
\end{equation}

\paragraph{Proposition (alignment).}
Let the metadata residue list be $(\mathrm{res}_0,\dots,\mathrm{res}_{R-1})$. The
supervised \co{gather} builds $G$ with
$G_k = \mathrm{ESM2}\big[\mathrm{res}_k.\text{\texttt{chain\_id}}\big]\big[\mathrm{res}_k.\text{\texttt{sequence\_index}}\big]$.
Our $F_k = \mathrm{ExportHead}\big(\mathrm{pool}_{\,i:\ \text{\texttt{atom\_to\_residue}}_i = k}\, h_i\big)$.
Since \co{atom_to_residue} indexes the same residue space that \co{residues[]} is
ordered by (dataset schema guarantee), $F_k$ and $G_k$ refer to the same residue
$\mathrm{res}_k$. Hence $\mathrm{Fusion}(G_k, F_k)$ is well posed for every $k$, and
the precondition \co{gnn.shape[0] == plm.shape[0]} holds. \hfill$\blacksquare$

This proposition is \emph{asserted by a test} on real metadata
(\S\ref{sec:tests}), never merely assumed.

\section{Implementation plan (ordered; each step closed by its tests)}

\begin{enumerate}[leftmargin=1.6em,itemsep=3pt]
  \item \textbf{\co{data/}} --- \co{AtomicGraph.from_release} $+$ streaming
  \texttt{pdb\_redo} by split via \co{ReleaseReader}; validate schema, assert finite.
  \item \textbf{\co{surface/generate.py}} --- SDF sampling, projection, normals,
  curvature. Lock with the analytic sphere test \emph{before} anything else.
  \item \textbf{\co{surface/chemistry.py}, \co{patches.py}, \co{correspond.py}} ---
  per-point chemistry; FPS\,$+$\,KNN\,$+$\,Morton; exact atom-region map.
  \item \textbf{\co{encoders/}} --- atomic GNN and surface encoder, SE(3)-invariant
  via \co{geometry.py}.
  \item \textbf{\co{objectives/}} --- \co{vq} $\to$ \co{masking} $\to$
  \co{contrastive} ($A$) $\to$ \co{reconstruct} ($B$) $\to$ \co{losses}.
  \item \textbf{\co{model.py} $+$ \co{train.py}} --- wire; overfit a tiny subset as
  the first real signal; add AMP, grad-clip, deterministic resume.
  \item \textbf{\co{prepare_pretrain_surfaces.py}} --- cache surfaces to NPZ shards
  (280k graphs will bottleneck on-the-fly generation).
  \item \textbf{\co{export.py}} --- per-residue pooling in \co{residues[]} order;
  emit $[R,D]$; record $D$ in \co{config.json}.
\end{enumerate}

\section{Test plan (meaningful, value-level)}
\label{sec:tests}

Tests check \emph{returned values and invariants}, not types. Expected values are
stated so a human can confirm them.

\begin{itemize}[leftmargin=1.4em,itemsep=3pt]
  \item \textbf{Surface oracle.} One carbon atom $\Rightarrow$ surface is a sphere of
  radius $r_{\mathrm{vdw}}+\text{probe}$: all points within tolerance, normals radial
  ($n \parallel (x-c)$), curvature $\approx 1/r$. Two atoms at a known distance
  $\Rightarrow$ known saddle.
  \item \textbf{Encoder invariances.} A random rotation$+$translation of
  \co{positions} leaves per-atom/residue embeddings unchanged ($\mathrm{atol}\approx
  10^{-5}$); permuting atom order permutes outputs identically.
  \item \textbf{VQ straight-through.} $z = e_\kappa \Rightarrow
  \mathcal{L}_{\mathrm{vq}}\approx 0$ and code $=\kappa$; finite-difference the
  straight-through gradient against central differences (worst error $< 10^{-4}$).
  \item \textbf{InfoNCE known answers.} All-equal logits $\Rightarrow \log M$; a
  dominant diagonal $\Rightarrow \to 0$.
  \item \textbf{Masking.} Visible $\cup$ masked $=$ all, disjoint, and
  $|\Omega|/M = \delta$ within one patch.
  \item \textbf{Correspondence.} A toy with atoms under one known patch $\Rightarrow$
  \co{atom_neighborhoods} returns exactly those atom indices.
  \item \textbf{Export alignment (the contract).} On real metadata,
  \co{residue_features} returns $R$ rows in \co{residues[]} order; the identity order
  (checksum of $(\text{\texttt{chain\_id}},\text{\texttt{sequence\_index}})$) matches what
  \co{gather} would index; and $D$ equals \co{config.feature_dim}.
  \item \textbf{Pipeline smoke.} A tiny synthetic protein $\Rightarrow$ full
  forward/loss/backward; every per-term loss finite and present; total loss
  \emph{strictly decreases} over $\sim$20 steps on memorizable data.
\end{itemize}

\section{Error policy --- no silent fallback}

Three tiers, used consistently:
\begin{description}[leftmargin=1.4em,itemsep=2pt]
  \item[\texttt{assert}] internal invariants that are impossible if the code is
  correct (post-op shape agreements). Never load-bearing on external input.
  \item[\texttt{raise ValueError}] explicit message, for malformed NPZ,
  shape/dtype mismatch, non-finite values, split leakage. Validate at the top of
  every \co{forward}.
  \item[\texttt{warnings.warn}] recoverable-but-notable only (polymer break, an
  under-filled patch). Surfaced, never silently patched.
\end{description}
No swallowing \co{try/except}, no silent defaults, no hidden recovery.

\section{Code-quality standard}

\begin{itemize}[leftmargin=1.4em,itemsep=2pt]
  \item \textbf{One responsibility per file.} The layout in \S8 is the
  encapsulation boundary; modules do not reach through each other. Surface
  generation does not know about encoders; objectives do not know how surfaces were
  built.
  \item \textbf{Simple over clever.} No deep inheritance, no metaprogramming, no
  premature abstraction. Composition over inheritance. \co{nn.Module}s hold only
  parameters; \co{surface/}, \co{masking}, \co{correspond} are pure functions of
  their inputs.
  \item \textbf{No magic constants.} Every tunable lives in \co{config.py}
  dataclasses; nothing is hard-coded in the body of a function.
  \item \textbf{Self-documenting contracts.} Every public function's docstring
  states input shapes/dtypes, output shapes/dtypes, and the one invariant it
  guarantees. Shapes are asserted at boundaries.
  \item \textbf{Debuggable.} Short functions, early validation, line-of-sight
  control flow. Each function is independently testable (mirroring the supervised
  \co{test_reference.py} discipline). Determinism is plumbed through a single seed
  in \co{config.py}.
  \item \textbf{No code jams.} If a function needs a comment to explain a block,
  that block is probably its own function.
\end{itemize}

\section{Run and configuration conventions (match the supervised overlay)}

\begin{itemize}[leftmargin=1.4em,itemsep=2pt]
  \item CLI \co{--out} must not already exist (\co{mkdir(exist_ok=False)}), to
  protect prior runs.
  \item Hash all inputs into the run sidecar (\co{inputs.sha256}); record explicit
  provenance and honest status strings in \co{config.json}.
  \item Seed everything through \co{config.seed}
  (\co{torch.manual_seed}, \co{np.random.default_rng}); support deterministic
  resume.
\end{itemize}

\section*{Appendix: default configuration}
\addcontentsline{toc}{section}{Appendix: default configuration}

\begin{lstlisting}
SurfaceConfig:  probe_radius=1.4  points_per_atom=20  sdf_sigma=1.0
                project_steps=20  dedup_radius=0.7  level=0.0
PretrainConfig: feature_dim D=128           # == downstream gnn_dim
                patch_size Kp=32  downsample_ratio rho=0.2  atom_region_radius=8.0
                mask_ratio delta=0.5
                codebook_size K=1024  code_dim d_c=64  commitment beta=0.25
                temperature tau=0.1
                lambda_contrastive=1.0  lambda_reconstruct=1.0  lambda_vq=1.0
                alpha_geo=1.0  alpha_chem=1.0  seed=230224
\end{lstlisting}

\noindent\textbf{Two values to pin before coding step 2:} \co{feature_dim} $D$
(defaulted to 128; it becomes the downstream \co{gnn_dim}) and whether surfaces are
cached or generated on-the-fly (caching strongly recommended --- 280k graphs is a
lot of SDF work per epoch).

\end{document}