"""TRAIN-only numerical equivalence audit; never evaluates task metrics/test data."""
from __future__ import annotations

import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .asep_experiment import inputs
from .geometry_surface import GeometrySurfaceModel
from .link_surface import LinkSurfaceModel, link_loss
from .models import load_upstream_encoder
from .propagation_surface import PropagationSurfaceModel
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_digest(state):
    value = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value.update(key.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().contiguous().numpy().tobytes())
    return value.hexdigest()


def differences(left, right):
    maxima, absolute, total, squared = {}, 0., 0, 0.
    none_mismatches = []
    for key in left:
        a, b = left[key], right[key]
        if (a is None) != (b is None):
            none_mismatches.append(key)
        if a is None or b is None:
            continue
        delta = (a.detach().double() - b.detach().double()).abs()
        maxima[key] = float(delta.max()) if delta.numel() else 0.
        absolute += float(delta.sum())
        squared += float(delta.square().sum())
        total += delta.numel()
    return dict(max_abs=max(maxima.values(), default=0.), mean_abs=absolute/max(total, 1),
                l2=squared**.5, grad_none_mismatches=none_mismatches,
                largest_parameters=sorted(maxima.items(), key=lambda item: item[1], reverse=True)[:5])


def constructors(encoder):
    models, hashes, rng = {}, {}, {}
    for name in ("geometry", "link", "propagation", "link_repeat_a", "link_repeat_b"):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        if name == "geometry":
            reference = GeometrySurfaceModel(encoder, "geometry_graph", 64)
            torch.manual_seed(7)
            model = GeometrySurfaceModel(encoder, "baseline", 64)
        elif name.startswith("link"):
            reference = LinkSurfaceModel(encoder, "link_graph", 64)
            torch.manual_seed(7)
            model = LinkSurfaceModel(encoder, "baseline", 64)
        else:
            reference = None
            model = PropagationSurfaceModel(encoder, "baseline", 64)
        if reference is not None:
            state = model.state_dict()
            for key, value in reference.state_dict().items():
                if key in state and state[key].shape == value.shape:
                    state[key] = value
            model.load_state_dict(state)
        models[name] = model.train()
        hashes[name] = state_digest(model.state_dict())
        rng[name] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    if len(set(hashes.values())) != 1 or len(set(rng.values())) != 1:
        raise ValueError("Actual harness initialization/RNG differs")
    return models, hashes, rng


def forward_values(outputs):
    return {f"{index}/{key}": output[key] for index, output in enumerate(outputs) for key in ("node", "coarse")}


def run_case(encoder, batches, threads, deterministic=False):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)
    models, hashes, rng = constructors(encoder)
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
                  for name, model in models.items()}
    order_rng = random.Random(99173)
    steps = []
    for index, batch in enumerate(batches):
        order = list(models)
        order_rng.shuffle(order)
        outputs, losses, gradients, clip_norms, rng_consumed = {}, {}, {}, {}, {}
        for name in order:
            model, optimizer = models[name], optimizers[name]
            optimizer.zero_grad()
            before = torch.get_rng_state().clone()
            out = model.forward_batch([inputs(sample) for sample in batch])
            if name == "geometry":
                terms = [F.binary_cross_entropy_with_logits(o["node"], s["labels"]["y_g"])
                         + F.binary_cross_entropy_with_logits(o["coarse"], s["labels"]["coarse_y_g"])
                         for o, s in zip(out, batch)]
            elif name.startswith("link"):
                terms = [link_loss(o, s["labels"], 0.) for o, s in zip(out, batch)]
            else:
                terms = [surface_loss(o, s["labels"], "bce") for o, s in zip(out, batch)]
            loss = torch.stack(terms).mean()
            outputs[name] = {key: value.detach().clone() for key, value in forward_values(out).items()}
            losses[name] = float(loss.detach())
            loss.backward()
            gradients[name] = {key: None if parameter.grad is None else parameter.grad.detach().clone()
                               for key, parameter in model.named_parameters()}
            clip_norms[name] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.))
            optimizer.step()
            rng_consumed[name] = not torch.equal(before, torch.get_rng_state())
        comparisons = {}
        for left, right in (("geometry", "link"), ("geometry", "propagation"),
                            ("link", "propagation"), ("link_repeat_a", "link_repeat_b"),
                            ("link", "link_repeat_a")):
            comparisons[left+"__"+right] = dict(
                loss_abs=abs(losses[left]-losses[right]),
                forward=differences(outputs[left], outputs[right]),
                preclip_gradient=differences(gradients[left], gradients[right]),
                poststep_parameters=differences(models[left].state_dict(), models[right].state_dict()))
        steps.append(dict(step=index+1, ids=[sample["id"] for sample in batch], execution_order=order,
                          losses=losses, clip_norms=clip_norms, rng_consumed=rng_consumed, comparisons=comparisons))
        print("threads", threads, "deterministic", deterministic, "step", index+1,
              "geo/link grad", comparisons["geometry__link"]["preclip_gradient"]["max_abs"],
              "link replicas grad", comparisons["link_repeat_a__link_repeat_b"]["preclip_gradient"]["max_abs"], flush=True)
    state = {name: {key: value.detach().clone() for key, value in model.state_dict().items()}
             for name, model in models.items()}
    return dict(threads=threads, deterministic_algorithms=deterministic,
                initialization_sha256=hashes, postinitialization_rng_sha256=rng,
                steps=steps, final_state_sha256={name: state_digest(values) for name, values in state.items()}), state


def main():
    output = ROOT / "results/baseline_wrapper_numerical_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to replace an existing diagnostic")
    split_path = ROOT / "results/asep_inner_antigen_split.json"
    cache_path = ROOT / "data/processed/asep_surface.pt"
    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    split = json.loads(split_path.read_text())["split"]
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    random.seed(7)
    order = [byid[identifier] for identifier in split["train"]]
    random.shuffle(order)
    batches = []
    for start in range(0, len(order), 8*16):
        pool = sorted(order[start:start+8*16], key=lambda sample: len(sample["x_g"]))
        batches.extend([pool[index:index+8] for index in range(0, len(pool), 8)])
    random.shuffle(batches)
    batches = batches[:8]
    if any(sample["id"] not in split["train"] for batch in batches for sample in batch):
        raise ValueError("Only inner TRAIN samples are allowed")
    encoder_path = ROOT / "tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(encoder_path)
    cases, states = [], []
    for threads, deterministic in ((1, False), (2, False), (2, True)):
        case, state = run_case(encoder, batches, threads, deterministic)
        cases.append(case)
        states.append(state)
    cross_case = {}
    for left, right in ((0, 1), (1, 2)):
        cross_case[f"case{left}__case{right}"] = {
            name: differences(states[left][name], states[right][name]) for name in states[left]}
    source_names = ["baseline_wrapper_diagnostic.py", "geometry_surface.py", "link_surface.py",
                    "propagation_surface.py", "asep_surface_models.py", "asep_surface_batch.py",
                    "geometry_experiment.py", "link_surface_experiment.py", "propagation_surface_experiment.py",
                    "surface_objectives.py", "models.py", "asep_experiment.py"]
    source_paths = [ROOT / "src/gnn_extensions" / name for name in source_names] + [split_path, cache_path, encoder_path]
    result = dict(protocol="TRAIN-only short numerical trajectory diagnostic; no validation or test task metrics/predictions",
                  settings=dict(seed=7, dim=64, actual_seed7_epoch1_training_schedule_first_batches=8,
                                batch_size=8, adamw_lr=.001, adamw_weight_decay=.001, gradient_clip=5.,
                                execution_order_seed=99173, baseline_objective="Fine BCE+coarse BCE; contact/ranking losses disabled"),
                  environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                   machine=platform.machine(), processor=platform.processor(),
                                   torch_build=torch.__config__.show()),
                  source_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in source_paths},
                  cases=cases, cross_case_final_parameters=cross_case,
                  scope="Identical actual training mini-batches/weights with randomized wrapper execution order, plus same-wrapper replicas;8optimizer steps only. No full-training reproducibility claim.")
    output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
