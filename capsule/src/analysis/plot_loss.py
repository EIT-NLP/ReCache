#!/usr/bin/env python3
"""Plot train and eval loss vs epoch from trainer_state.json.
Usage: python plot_loss.py <path/to/trainer_state.json>
Output: train_eval_loss.png in the same directory as the JSON.
python plot_loss.py 17b/config_00/checkpoint-154/trainer_state.json
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("Usage: python plot_loss.py <path/to/trainer_state.json>", file=sys.stderr)
    sys.exit(1)
state_path = Path(sys.argv[1]).resolve()
if not state_path.is_file():
    print(f"Not a file: {state_path}", file=sys.stderr)
    sys.exit(1)

with open(state_path) as f:
    state = json.load(f)

# Title from path, e.g. .../base/checkpoint-180/trainer_state.json -> "base / checkpoint-180"
try:
    p, gp = state_path.parent, state_path.parent.parent
    title_label = f"{gp.name} / {p.name}" if gp.exists() else p.name
except Exception:
    title_label = state_path.parent.name

history = state["log_history"]
train_epochs, train_losses = [], []
eval_epochs, eval_losses = [], []

for entry in history:
    if "loss" in entry and "eval_loss" not in entry:
        train_epochs.append(entry["epoch"])
        train_losses.append(entry["loss"])
    if "eval_loss" in entry:
        eval_epochs.append(entry["epoch"])
        eval_losses.append(entry["eval_loss"])

fig, ax = plt.subplots(figsize=(640 / 96, 420 / 96), dpi=96, facecolor="#fafafa")
ax.set_facecolor("#fafafa")
ax.plot(train_epochs, train_losses, color="#1f77b4", linewidth=2.5, marker="o", markersize=4, label="Train loss")
ax.plot(eval_epochs, eval_losses, color="#ff7f0e", linewidth=2.5, marker="o", markersize=4, label="Eval loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title(f"{title_label}: Train / Eval Loss vs Epoch", fontsize=14, fontweight="bold")
ax.legend(loc="upper right")
ax.grid(True, color="#e0e0e0", linewidth=0.5)
ax.tick_params(colors="#333")
plt.tight_layout()

out_path = state_path.parent / "train_eval_loss.png"
fig.savefig(out_path, dpi=96, bbox_inches="tight", facecolor="#fafafa")
plt.close(fig)
print(f"Saved: {out_path}")
