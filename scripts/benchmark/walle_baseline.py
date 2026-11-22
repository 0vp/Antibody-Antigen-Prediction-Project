"""Train and score WALLE on this project's split.

WALLE has its own data contract, so it gets its own script rather than an arm of
``training.train``: the antibody graph is CDR residues only, the antigen graph is surface
residues only, intra-graph edges are rebuilt from heavy-atom distances, and the objective
is over the bipartite contact matrix rather than per residue.

Faithfulness and its limits are documented in ``models.walle``. The short version: both
towers get ESM2 because this release ships no AntiBERTy, which AsEP's own ablation says
costs WALLE about a quarter of its MCC, and contacts are this benchmark's 4 A rather than
WALLE's 4.5 A so that every arm answers the same question.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

from evaluation.metrics import ScoreCollector
from models.walle import Walle, epitope_logits, walle_loss
from training.dataset import DataConfig, ReleaseDataset

#: WALLE's own intra-graph cutoff, kept even though the labels are this project's 4 A.
INTRA_CUTOFF = 4.5


def residue_edges(positions: np.ndarray, atom_to_residue: np.ndarray, keep: np.ndarray) -> Tensor:
    """Residue adjacency from heavy-atom proximity, restricted to the kept residues.

    Two residues are linked when any pair of their heavy atoms is within
    ``INTRA_CUTOFF``. Output is ``[2, E]`` with both directions present and indices into
    the *kept* residue ordering, which is what the GCN layer expects.
    """
    selected = np.flatnonzero(keep)
    renumber = np.full(len(keep), -1, dtype=np.int64)
    renumber[selected] = np.arange(len(selected))
    atom_rows = renumber[atom_to_residue]
    atoms = np.flatnonzero(atom_rows >= 0)
    if atoms.size == 0:
        return torch.empty(2, 0, dtype=torch.long)
    tree = cKDTree(positions[atoms])
    pairs = np.array(sorted(tree.query_pairs(INTRA_CUTOFF)), dtype=np.int64)
    if pairs.size == 0:
        return torch.empty(2, 0, dtype=torch.long)
    source = atom_rows[atoms[pairs[:, 0]]]
    target = atom_rows[atoms[pairs[:, 1]]]
    off_diagonal = source != target
    source, target = source[off_diagonal], target[off_diagonal]
    both = np.concatenate([np.stack([source, target]), np.stack([target, source])], axis=1)
    return torch.from_numpy(np.unique(both, axis=1))


def prepare(item: dict) -> dict | None:
    """One complex as WALLE consumes it, or ``None`` when it cannot be built.

    The antibody keeps CDR residues, the antigen keeps residues with any solvent
    accessibility. A complex with no CDR residue or no scored antigen residue is skipped
    rather than padded, and the caller reports how many were lost.
    """
    antibody, antigen = item["antibody"], item["antigen"]
    # cdr_feats is a one-hot over framework plus the six CDRs, with a trailing
    # "mapping known" flag; a CDR residue is one whose region is not framework.
    cdr = antibody["cdr_feats"]
    antibody_keep = (cdr[:, 1:-1].sum(axis=1) > 0) if cdr.shape[1] > 2 else np.zeros(len(cdr), bool)
    antigen_keep = item["antigen_surface"] & item["epitope_mask"]
    if antibody_keep.sum() == 0 or antigen_keep.sum() == 0:
        return None
    return {
        "antibody_feats": torch.from_numpy(antibody["plm_feats"][antibody_keep]).float(),
        "antigen_feats": torch.from_numpy(antigen["plm_feats"][antigen_keep]).float(),
        "antibody_edges": residue_edges(
            antibody["positions"], antibody["atom_to_residue"], antibody_keep
        ),
        "antigen_edges": residue_edges(
            antigen["positions"], antigen["atom_to_residue"], antigen_keep
        ),
        "pair_labels": torch.from_numpy(
            item["contact_matrix"][np.ix_(antibody_keep, antigen_keep)]
        ),
        "node_labels": torch.from_numpy(item["epitope_labels"][antigen_keep]),
    }


def load_split(
    root: Path,
    split: str,
    limit: int | None,
    cohort: str | None,
    rsa_threshold: float | None = None,
) -> list[dict]:
    data = ReleaseDataset(
        DataConfig(
            root=root,
            split=split,
            limit=limit,
            cohort=cohort,
            use_plm=True,
            rsa_threshold=rsa_threshold,
        )
    )
    built, skipped = [], 0
    for index in range(len(data)):
        item = data[index]
        antigen_residues = item["antigen"]["residue_count"]
        # contact_pairs is [2, K]: row 0 antibody residue index, row 1 antigen index.
        pairs = np.asarray(item["contact_pairs"]).reshape(2, -1)
        matrix = np.zeros((item["antibody"]["residue_count"], antigen_residues), dtype=bool)
        if pairs.shape[1]:
            matrix[pairs[0], pairs[1]] = True
        item["contact_matrix"] = matrix
        # residue_feats column 3 is the release's own surface flag (residue SASA > 0),
        # which is the closest thing here to WALLE's DSSP rsa > 0 antigen filter.
        item["antigen_surface"] = item["antigen"]["residue_feats"][:, 3] > 0
        prepared = prepare(item)
        if prepared is None:
            skipped += 1
            continue
        built.append(prepared)
    print(f"{split}: {len(built)} complexes built, {skipped} skipped", flush=True)
    return built


def evaluate(model: Walle, examples: list[dict], device, threshold=None) -> dict:
    model.eval()
    scores = ScoreCollector()
    with torch.no_grad():
        for example in examples:
            moved = {k: v.to(device) for k, v in example.items()}
            node = torch.sigmoid(epitope_logits(model(moved)))
            scores.add(node.cpu().numpy(), example["node_labels"].numpy())
    return scores.summary("epitope", threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cohort")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=230224)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--rsa-threshold",
        type=float,
        help="score only antigen residues at or above this RSA, as the SurfBind paper does",
    )
    parser.add_argument(
        "--eval-checkpoint", type=Path, help="score this checkpoint instead of training"
    )
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-out", type=Path, help="where to write the scores")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if args.eval_checkpoint:
        # Eval-only: rebuild the split under whatever residue population was asked for
        # and re-score a finished arm, so every arm can be reported both ways.
        examples = load_split(
            args.data_root, args.eval_split, args.limit_eval, args.cohort, args.rsa_threshold
        )
        width = examples[0]["antibody_feats"].shape[1]
        model = Walle(width, width).to(device)
        state = torch.load(args.eval_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        scores = evaluate(model, examples, device, state["threshold"])
        target = args.eval_out or (args.run_dir / f"{args.eval_split}.json")
        target.write_text(json.dumps(scores, indent=2) + "\n")
        print(json.dumps(scores), flush=True)
        return
    data = {
        split: load_split(
            args.data_root,
            split,
            args.limit_train if split == "train" else args.limit_eval,
            args.cohort,
            args.rsa_threshold,
        )
        for split in ("train", "validation", "test")
    }
    width = data["train"][0]["antibody_feats"].shape[1]
    model = Walle(width, width).to(device)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    # AsEP's optimiser: Adam, lr 1e-3, no weight decay, StepLR(10, 0.9).
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=10, gamma=0.9)

    best, best_epoch, metrics_path = -1.0, -1, args.run_dir / "metrics.jsonl"
    order = np.arange(len(data["train"]))
    for epoch in range(args.epochs):
        model.train()
        np.random.shuffle(order)
        started, total = time.monotonic(), 0.0
        for index in order:
            example = {k: v.to(device) for k, v in data["train"][index].items()}
            optimiser.zero_grad()
            loss, _, _ = walle_loss(model(example), example["pair_labels"])
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
        schedule.step()
        scores = evaluate(model, data["validation"], device)
        record = {
            "epoch": epoch,
            "train_loss": total / max(len(order), 1),
            "seconds": round(time.monotonic() - started, 1),
            **scores,
        }
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        # AsEP selects on validation epitope MCC; we keep that rather than switching to
        # the AP this project reports, so the baseline is tuned the way its authors tune it.
        current = scores.get("epitope_mcc", float("nan"))
        if current == current and current > best:
            best, best_epoch = current, epoch
            torch.save(
                {"model": model.state_dict(), "threshold": scores["epitope_threshold"]},
                args.run_dir / "best.pt",
            )
        elif epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch}; best was {best_epoch}", flush=True)
            break

    state = torch.load(args.run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    result = evaluate(model, data["test"], device, state["threshold"])
    (args.run_dir / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    print("TEST", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
