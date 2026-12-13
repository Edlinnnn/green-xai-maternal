"""Figure 2 of paper 2: extraction accuracy on scanned reports by layout (v1 vs v2).

Reads the summary written by eval/eval_extraction.py and saves Fig2.pdf / Fig2.png
in the current folder.

    python eval/make_reports.py --set test
    python eval/eval_extraction.py --set test
    python paper2/fig2.py            # or: python paper2/fig2.py path/to/test_extraction_summary.csv
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval/results/test_extraction_summary.csv")
rows = {(r["version"], r["format"]): r for r in csv.DictReader(open(csv_path, newline=""))}
n = {"colon": 85, "dense": 96, "table": 107, "all": 288}  # target values per layout in the test set


def accs(version):
    r = rows[(version, "scan")]
    return [float(r["acc_colon"]), float(r["acc_dense"]), float(r["acc_table"]), float(r["end_to_end_accuracy"])]


v1, v2 = accs("v1"), accs("v2")
groups = [f"Colon\n(n = {n['colon']})", f"Dense\n(n = {n['dense']})", f"Table\n(n = {n['table']})", f"All\n(n = {n['all']})"]

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.linewidth": 0.6, "hatch.linewidth": 0.6, "hatch.color": "white"})
fig, ax = plt.subplots(figsize=(4.4, 2.6))
x = range(len(groups))
w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in x], v1, w, color="#f47230", hatch="////", label="v1 (baseline)", edgecolor="white", linewidth=0)
b2 = ax.bar([i + w / 2 + 0.01 for i in x], v2, w, color="#257de0", label="v2 (proposed)", linewidth=0)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=8, color="#191919")
ax.set_ylim(0.75, 1.03)
ax.set_xticks(list(x))
ax.set_xticklabels(groups)
ax.set_ylabel("Accuracy (scanned reports)")
ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#999999")
ax.tick_params(colors="#444444", length=2)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
fig.tight_layout(pad=0.3)
fig.savefig("Fig2.pdf")
fig.savefig("Fig2.png", dpi=200)
print("Saved Fig2.pdf and Fig2.png from", csv_path)
