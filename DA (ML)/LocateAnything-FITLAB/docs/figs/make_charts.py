"""Build the data charts of the course report (vector PDF, IEEE column width).

Numbers come from results/summary_2026-11-05.md, results/c5_dev.md and
results/c3_ntp_vs_mtp.md (copied here so the script has no runtime deps on runs/).
Style follows the reference paper (arXiv 2503.06661, Fig. 5): matplotlib sans font, full
frame, light grid, framed legend, the proposed method in near-black and baselines in
light grey/beige; categorical colours are the muted sky blue / red / olive / sand of its
t-SNE plots.

Usage: python make_charts.py   (writes chart_*.pdf next to this file)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#555555",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "pdf.fonttype": 42,
})

OURS = "#333333"                           # proposed / main series
GREYS = ["#C9CBB5", "#A6A6A6", "#7F7F7F"]  # baselines (beige-grey, light, mid)
SKY, RED, OLIVE, SAND, ORANGE = "#80C8E8", "#D06868", "#9DB880", "#E0C870", "#F08050"
COLW = 3.45  # IEEE column width in inches


def style(ax, grid="both"):
    ax.grid(axis=grid, color="#E3E3E3", lw=0.5, zorder=0)
    ax.tick_params(length=2.2, color="#555555")
    ax.set_axisbelow(True)


def legend(ax, **kw):
    lg = ax.legend(frameon=True, fancybox=False, edgecolor="#BBBBBB", framealpha=1.0, **kw)
    lg.get_frame().set_linewidth(0.5)
    return lg


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


DS = ["SROIE", "HierText", "DocLayNet", "Dense200", "COCO"]

# ---------------------------------------------------------------- (a) speed vs quality
F1 = {"SROIE": (38.1, 38.0, 66.2), "HierText": (29.5, 29.7, 46.6), "DocLayNet": (67.1, 77.5, 79.5),
      "Dense200": (47.9, 62.2, 65.4), "COCO": (77.7, 77.2, 77.4)}          # fast, hybrid, slow
SP = {"SROIE": (3.61, 2.53), "HierText": (2.77, 2.64), "DocLayNet": (3.24, 2.15),
      "Dense200": (4.28, 2.74), "COCO": (2.23, 1.71)}                       # fast, hybrid speed-up
DCOL = dict(zip(DS, [SKY, RED, OLIVE, SAND, "#9E9E9E"]))

fig, ax = plt.subplots(figsize=(COLW * 0.49, 1.5))
for ds in DS:
    xs = [1.0, SP[ds][1], SP[ds][0]]
    ys = [F1[ds][2], F1[ds][1], F1[ds][0]]
    ax.plot(xs, ys, color=DCOL[ds], lw=1.2, zorder=2)
    for x, y, mk in zip(xs, ys, ["o", "s", "^"]):
        ax.scatter([x], [y], s=14, marker=mk, color=DCOL[ds], edgecolor=OURS, lw=0.4, zorder=3)
ax.set_xlabel("Tăng tốc so với slow (lần)")
ax.set_ylabel("F1@mIoU (×100)")
ax.set_xlim(0.7, 4.6)
ax.set_ylim(20, 88)
ax.set_yticks([20, 40, 60, 80])
h = [plt.Line2D([], [], color=DCOL[d], lw=1.2) for d in DS]
m = [plt.Line2D([], [], color="white", marker=k, markeredgecolor=OURS, lw=0, ms=3.2) for k in ("o", "s", "^")]
legend(ax, handles=h + m, labels=DS + ["slow", "hybrid", "fast"], ncol=3, loc="lower center",
       bbox_to_anchor=(0.45, 1.01), fontsize=5.6, handlelength=1.0, columnspacing=0.5, labelspacing=0.15,
       borderpad=0.3, handletextpad=0.3)
style(ax)
save(fig, "chart_tradeoff.pdf")

# ---------------------------------------------------------------- (b) NTP vs MTP coordinate precision
D4 = ["SROIE", "HierText", "DocLayNet", "COCO", "Tất cả"]
MTP = [62.9, 59.4, 77.7, 17.6, 58.8]
RS8 = [64.0, 61.4, 78.5, 18.7, 60.4]
NTP = [66.0, 70.0, 85.1, 30.2, 67.7]
fig, ax = plt.subplots(figsize=(COLW * 0.49, 1.5))
x = np.arange(len(D4))
w = 0.27
for i, (lab, v, c) in enumerate([("MTP", MTP, GREYS[0]), ("MTP chấm lại ±8", RS8, GREYS[2]), ("NTP", NTP, OURS)]):
    ax.bar(x + (i - 1) * w, v, w * 0.9, color=c, label=lab, zorder=2, edgecolor="white", lw=0.3)
ax.set_xticks(x)
ax.set_xticklabels(D4, rotation=35, ha="right", rotation_mode="anchor")
ax.set_ylabel("Tọa độ lệch ≤ 1 bin (%)")
ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
legend(ax, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, fontsize=5.2, handlelength=0.9,
       columnspacing=0.5, handletextpad=0.3, borderpad=0.3, labelspacing=0.15)
style(ax, "y")
save(fig, "chart_ntp_mtp.pdf")

# ---------------------------------------------------------------- (c) error composition (C5, dev, 3 seeds)
C5 = {("SROIE", "fast"): (77.0, 0.1, 3.2, 8.6, 11.1), ("SROIE", "slow"): (96.9, 0.0, 1.3, 1.5, 0.4),
      ("HierText", "fast"): (63.3, 0.2, 2.3, 4.9, 29.3), ("HierText", "slow"): (89.5, 0.3, 2.3, 3.5, 4.5),
      ("DocLayNet", "fast"): (82.1, 0.4, 1.7, 5.3, 10.5), ("DocLayNet", "slow"): (85.9, 0.0, 0.7, 3.8, 9.5),
      ("Dense200", "fast"): (48.5, 0.4, 2.9, 9.9, 38.4), ("Dense200", "slow"): (93.0, 0.8, 2.4, 3.1, 0.7),
      ("COCO", "fast"): (88.3, 0.0, 0.0, 1.3, 10.4), ("COCO", "slow"): (93.9, 0.0, 0.0, 1.9, 4.2)}
KINDS = ["Đúng", "Trùng", "Ghép lai", "Lệch vị trí", "Nền"]
KCOL = [SKY, "#A05050", SAND, OLIVE, ORANGE]
fig, ax = plt.subplots(figsize=(COLW, 1.95))
labels, ys, y = [], [], 0.0
for ds in DS:
    for mode in ("fast", "slow"):
        left = 0
        for v, c in zip(C5[(ds, mode)], KCOL):
            ax.barh(y, v, left=left, color=c, height=0.74, edgecolor="white", lw=0.4, zorder=2)
            left += v
        labels.append(f"{ds} {mode}")
        ys.append(y)
        y += 1
    y += 0.45
ax.set_yticks(ys)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Tỉ lệ trên số box dự đoán (%)")
legend(ax, handles=[Rectangle((0, 0), 1, 1, color=c) for c in KCOL], labels=KINDS, ncol=5,
       loc="lower center", bbox_to_anchor=(0.42, 1.01), handlelength=1, columnspacing=0.8, borderpad=0.3)
style(ax, "x")
save(fig, "chart_errors.pdf")


# ---------------------------------------------------------------- (d) C2: fast-mode F1 per arm
# Dumbbell per dataset: arrow from stock fast to C2 v2 fast, slow (stock) as the target tick,
# C2 v1 as a hollow marker. Colours from the report palette (ablue, aorange, ared).
stock = [38.1, 29.5, 67.1, 47.9, 77.7]
v1 = [41.6, 30.9, 73.3, 43.8, 70.8]
v2 = [39.0, 32.1, 71.6, 53.6, 76.7]
slow = [66.2, 46.6, 79.5, 65.4, 77.4]
# deltas v2 - stock from the unrounded run metrics (bal, 3 decoding seeds)
delta = [0.928, 2.583, 4.553, 5.738, -1.013]
ABLUE, AORANGE, ARED, AGRAY = "#2F5597", "#C55A11", "#C00000", "#8C8C8C"
fig, ax = plt.subplots(figsize=(COLW, 1.55))
y = np.arange(5)[::-1].astype(float)
for yi, s0, a, b, sl, d in zip(y, stock, v1, v2, slow, delta):
    ax.plot([min(s0, b), sl], [yi, yi], color="#E6E6E6", lw=4.2, solid_capstyle="round", zorder=1)
    ax.annotate("", xy=(b, yi), xytext=(s0, yi), zorder=3,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=1.1,
                                color=ABLUE if b >= s0 else AORANGE, shrinkA=2.2, shrinkB=2.6))
    ax.scatter([s0], [yi], s=16, color="white", edgecolor=AGRAY, lw=0.9, zorder=4)
    ax.scatter([b], [yi], s=18, color=ABLUE if b >= s0 else AORANGE, edgecolor="white", lw=0.4, zorder=5)
    ax.scatter([a], [yi + 0.26], s=10, marker="v", color=AGRAY, lw=0, zorder=2)
    ax.plot([sl, sl], [yi - 0.27, yi + 0.27], color=ARED, lw=1.3, zorder=4)
    ax.text(1.03, yi, f"{d:+.1f}".replace("-", "\u2212"), transform=ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=ABLUE if d >= 0 else AORANGE)
ax.text(1.03, 4.62, "Δ", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=6.4,
        color="#555555")
ax.set_yticks(y)
ax.set_yticklabels(DS)
ax.set_xlim(25, 85)
ax.set_ylim(-0.6, 4.75)
ax.set_xlabel("F1@mIoU chế độ fast (×100)")
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)
ax.tick_params(axis="y", length=0)
h = [plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=AGRAY, mew=0.9),
     plt.Line2D([], [], marker="o", ls="", ms=3.8, color=ABLUE),
     plt.Line2D([], [], marker="v", ls="", ms=3.0, color=AGRAY),
     plt.Line2D([], [], marker="|", ls="", ms=6, mew=1.3, color=ARED)]
legend(ax, handles=h, labels=["gốc", "C2 v2 (đề xuất)", "C2 v1", "slow gốc"], ncol=4, loc="lower center",
       bbox_to_anchor=(0.45, 1.0), handlelength=1.0, columnspacing=1.0, handletextpad=0.3, borderpad=0.3)
style(ax, "x")
save(fig, "chart_c2.pdf")

print("charts written to", OUT)
