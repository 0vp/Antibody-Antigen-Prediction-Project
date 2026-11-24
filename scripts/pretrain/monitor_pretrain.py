"""Write a standalone HTML loss dashboard from a run's metrics.jsonl."""

import argparse
import html
import json
import math
from datetime import datetime
from pathlib import Path

PANELS = {
    "Total loss": ("total", "val_total"),
    "Contrastive loss and chance": ("contrastive", "val_contrastive", "contrastive_chance"),
    "Reconstruction": ("reconstruct", "val_reconstruct"),
    "Geometry": ("reconstruct_geometry", "val_reconstruct_geometry"),
    "Curvature": ("reconstruct_curvature", "val_reconstruct_curvature"),
    "Chemistry": ("reconstruct_chemistry", "val_reconstruct_chemistry"),
    "Code prediction": ("reconstruct_code", "val_reconstruct_code"),
    "Quantization": ("quantization", "val_quantization"),
    "Alignment and chance": ("alignment_accuracy", "val_alignment_accuracy", "alignment_chance"),
    "Codebook perplexity": ("vq_perplexity", "val_vq_perplexity"),
    "Gradient norm before clipping": ("grad_norm",),
    "Active codes per batch": ("active_codes", "val_active_codes"),
    "Most frequent code fraction": ("dominant_code_fraction", "val_dominant_code_fraction"),
    "Gradient clipping scale": ("gradient_clip_scale",),
    "Encoder gradients": ("grad_norm_atomic_encoder", "grad_norm_surface_encoder"),
    "Scaffold gradients": ("grad_norm_quantizer", "grad_norm_decoder"),
    "Encoder parameter norms": ("parameter_norm_atomic_encoder", "parameter_norm_surface_encoder"),
    "Scaffold parameter norms": ("parameter_norm_quantizer", "parameter_norm_decoder"),
    "Data loading wait, seconds": ("data_wait_seconds",),
    "Training step, seconds": ("step_seconds",),
    "Learning rate": ("learning_rate",),
    "Graphs per second, optimizer step": ("graphs_per_second",),
    "Peak GPU allocation, GiB": ("peak_gpu_gib",),
}
COLORS = ("#146c94", "#c65c28", "#7c6d94")


def read_metrics(path):
    rows = []
    lines = path.read_text().splitlines() if path.exists() else []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return rows


def chart(title, keys, rows, xlabel="step"):
    series = [
        [
            (row["step"], row[key])
            for row in rows
            if key in row and row[key] is not None and math.isfinite(row[key])
        ]
        for key in keys
    ]
    points = [p for line in series for p in line]
    if not points:
        return ""
    xmax = max(1, max(x for x, _ in points))
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    span = ymax - ymin or max(abs(ymax) * 0.1, 1e-6)
    ymin -= span * 0.05
    ymax += span * 0.05
    paths = []
    for color, line in zip(COLORS, series, strict=False):
        coords = " ".join(
            f"{55 + 470 * x / xmax:.2f},{175 - 145 * (y - ymin) / (ymax - ymin):.2f}"
            for x, y in line
        )
        paths.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.8"/>'
        )
        for x, y in line:
            paths.append(
                f'<circle cx="{55 + 470 * x / xmax:.2f}" '
                f'cy="{175 - 145 * (y - ymin) / (ymax - ymin):.2f}" r="2" fill="{color}">'
                f"<title>{xlabel} {x:.2f}, value {y:.6g}</title></circle>"
            )
    legend = " · ".join(
        f'<span style="color:{c}">{html.escape(k)}</span>'
        for c, k in zip(COLORS, keys, strict=False)
    )
    return (
        f"<section><h2>{html.escape(title)}</h2><div>{legend}</div>"
        '<svg viewBox="0 0 550 210"><path d="M55 25V175H530" fill="none" stroke="#aaa"/>'
        f'<text x="2" y="35">{ymax:.3g}</text><text x="2" y="175">{ymin:.3g}</text>'
        f'<text x="55" y="198">0</text><text x="460" y="198">{xlabel} {xmax:.0f}</text>'
        + "".join(paths)
        + "</svg></section>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    rows = read_metrics(args.run / "metrics.jsonl")
    config_path = args.run / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    status = "failed" if (args.run / "failure.json").exists() else config.get("status", "unknown")
    latest = rows[-1] if rows else {}
    gpu_rows = read_metrics(args.run / "gpu.jsonl")
    if gpu_rows:
        start = datetime.fromisoformat(gpu_rows[0]["timestamp"])
        for row in gpu_rows:
            row["step"] = (datetime.fromisoformat(row["timestamp"]) - start).total_seconds() / 60
    gpu_panels = {
        "GPU utilization, percent": ("gpu_utilization_percent",),
        "GPU memory use, MiB": ("memory_used_mib", "memory_total_mib"),
        "GPU memory activity, percent": ("memory_activity_percent",),
        "GPU power, watts": ("power_watts",),
        "GPU temperature, Celsius": ("temperature_c",),
    }
    gpu_status = (
        "No GPU telemetry recorded yet."
        if not gpu_rows
        else f"Latest GPU sample: {gpu_rows[-1]['timestamp']}. "
        f"{gpu_rows[-1].get('telemetry_error', '')}"
    )
    document = (
        '<!doctype html><meta charset="utf-8"><title>Pretraining monitor</title>'
        "<style>body{font:14px system-ui;max-width:1250px;margin:32px auto;"
        "padding:0 20px;color:#233044;background:#f6f8fb}h2{font-size:17px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(390px,1fr));"
        "gap:16px}section{background:white;border:1px solid #dde3eb;"
        "border-radius:8px;padding:18px}svg{width:100%}svg text{font-size:11px}"
        "</style><h1>Atomic pretraining</h1>"
        f"<p>Checkpoint status <b>{html.escape(status)}</b> · "
        f"Latest step <b>{latest.get('step', 0)}</b> · "
        f"Last metric {html.escape(latest.get('timestamp', 'unavailable'))}</p>"
        "<p>Snapshot. Regenerate to update. Check Slurm for live job state.</p>"
        "<p>Compare held-out geometry, curvature and chemistry against step zero. "
        "Alignment should rise relative to chance. Sustained perplexity near one "
        "indicates collapse. Validation losses are equal-weight batch means. "
        'Loss reduction alone does not establish downstream transfer.</p><div class="grid">'
        + "".join(chart(title, keys, rows) for title, keys in PANELS.items())
        + "</div><h1>GPU telemetry</h1><p>"
        + html.escape(gpu_status)
        + '</p><div class="grid">'
        + "".join(chart(title, keys, gpu_rows, "minutes") for title, keys in gpu_panels.items())
        + "</div>"
    )
    output = args.run / "monitor.html"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(document)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
