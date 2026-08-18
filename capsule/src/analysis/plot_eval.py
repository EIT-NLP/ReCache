#!/usr/bin/env python3
"""Plot eval loss / perplexity vs epoch from trainer_state.json (all present eval_* metrics).
Usage: python plot_eval.py <path/to/trainer_state.json>
Output: eval_loss_perplexity.png in the same directory as the JSON.
python plot_eval.py 17b/config_00/checkpoint-154/trainer_state.json
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("Usage: python plot_eval.py <path/to/trainer_state.json>", file=sys.stderr)
    sys.exit(1)
state_path = Path(sys.argv[1]).resolve()
if not state_path.is_file():
    print(f"Not a file: {state_path}", file=sys.stderr)
    sys.exit(1)

with open(state_path) as f:
    state = json.load(f)

try:
    p, gp = state_path.parent, state_path.parent.parent
    title_label = f"{gp.name} / {p.name}" if gp.exists() else p.name
except Exception:
    title_label = state_path.parent.name

series: dict[str, tuple[list, list]] = {}
for entry in state["log_history"]:
    if "eval_loss" not in entry:
        continue
    ep = entry["epoch"]
    for k, v in entry.items():
        if isinstance(v, (int, float)) and (k.endswith("_loss") or k.endswith("_perplexity")):
            epochs, vals = series.setdefault(k, ([], []))
            epochs.append(ep)
            vals.append(v)

loss_keys = sorted(k for k in series if k.endswith("_loss"))
ppl_keys = sorted(k for k in series if k.endswith("_perplexity"))
label = lambda k: k.removeprefix("eval_")

fig, ax1 = plt.subplots(figsize=(640 / 96, 420 / 96), dpi=96, facecolor="#fafafa")
ax1.set_facecolor("#fafafa")
for k in loss_keys:
    e, v = series[k]
    ax1.plot(e, v, linewidth=1.8, marker="o", markersize=3, label=label(k))
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.grid(True, color="#e0e0e0", linewidth=0.5)

ax2 = ax1.twinx()
for k in ppl_keys:
    e, v = series[k]
    ax2.plot(e, v, linewidth=1.8, linestyle="--", marker="x", markersize=3, label=label(k))
ax2.set_ylabel("Perplexity")

ax1.set_title(f"{title_label}: Eval metrics vs Epoch", fontsize=14, fontweight="bold")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7, ncol=2)
plt.tight_layout()

out_path = state_path.parent / "eval_loss_perplexity.png"
fig.savefig(out_path, dpi=96, bbox_inches="tight", facecolor="#fafafa")
plt.close(fig)
print(f"Saved: {out_path}")
