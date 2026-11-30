# Figure 1 of the report (figs/real/qual_small.png): one SROIE receipt, ground truth vs greedy
# fast (stock), fast (C2 v2) and slow (stock). Needs the P1 and C2 v2 run outputs (runs/, not in git).
# Run from the repo root:  PYTHONPATH=src python docs/figs/make_qual_small.py docs/figs/real/qual_small.png
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

from la.data.registry import load_dataset
from la.parse import parse_answer

OUT = sys.argv[1]
R = 'runs/coder-2474802010304/'
STOCK = R + '20261029-1923_p1_bal/preds.jsonl'
V2 = R + '20261103-1027_c2_eval_bal_c2_v2_s0/preds.jsonl'
# report palette (BaoCao_LocateAnything.tex): ablue, aorange; ground truth in magenta
BLUE, ORANGE, MAGENTA, INK, FRAME = '#2F5597', '#C55A11', '#D63384', '#222222', '#BBBBBB'

# same serif as the report (TeX Gyre Termes) when available
for f in font_manager.findSystemFonts(['/usr/share/texmf/fonts/opentype/public/tex-gyre']):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['TeX Gyre Termes', 'DejaVu Serif'], 'font.size': 6})


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def match(pred, gt, thr=0.5):
    """Greedy one-to-one matching at IoU >= thr; returns per-prediction hits and F1."""
    used, ok = set(), []
    for p in pred:
        best, bj = thr, -1
        for j, g in enumerate(gt):
            if j not in used and iou(p, g) >= best:
                best, bj = iou(p, g), j
        ok.append(bj >= 0)
        if bj >= 0:
            used.add(bj)
    f1 = 2 * sum(ok) / (len(pred) + len(gt)) if (pred or gt) else 1.0
    return ok, f1


def greedy_preds(path, ds, mode):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r['dataset'] == ds and r['mode'] == mode and r['greedy']:
            w, h = r['image_wh']
            items = parse_answer(r['raw_answer'], w, h).items
            out[r['sample_id']] = [it.xyxy for it in items if it.kind == 'box' and it.xyxy]
    return out


ds = 'SROIE'
samples = {s.sample_id: s for s in load_dataset(ds, 'bal')}
sf, vf, sl = greedy_preds(STOCK, ds, 'fast'), greedy_preds(V2, ds, 'fast'), greedy_preds(STOCK, ds, 'slow')
# the image with the largest fast F1@0.5 gain of C2 v2 (the caption says so)
best = None
for sid, s in samples.items():
    if sid in sf and sid in vf and sid in sl:
        gt = [g.xyxy for g in s.gt if g.kind == 'box' and not g.ignore]
        if 8 <= len(gt) <= 60:
            d = match(vf[sid], gt)[1] - match(sf[sid], gt)[1]
            if best is None or d > best[0]:
                best = (d, sid)
sid = best[1]
s = samples[sid]
gt = [g.xyxy for g in s.gt if g.kind == 'box' and not g.ignore]
im = Image.open(s.image_path).convert('RGB')
W, H = im.size
x0, x1 = max(0, min(b[0] for b in gt) - 0.02 * W), min(W, max(b[2] for b in gt) + 0.02 * W)
y0, y1 = max(0, min(b[1] for b in gt) - 0.015 * H), min(H, max(b[3] for b in gt) + 0.015 * H)

panels = [('Nhãn thật', None), ('fast gốc', sf[sid]), ('fast C2 v2', vf[sid]), ('slow gốc', sl[sid])]
aspect = (y1 - y0) / (x1 - x0)
pw = 3.45 / 4  # panel width in inches (IEEE column = 3.5 in)
fig, axes = plt.subplots(1, 4, figsize=(3.5, pw * aspect + 0.42), dpi=600)
for ax, (title, pred) in zip(axes, panels):
    ax.imshow(im, interpolation='lanczos')
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(FRAME); sp.set_linewidth(0.4)
    if pred is None:
        for b in gt:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=MAGENTA, lw=0.35))
        sub = f'{len(gt)} box'
    else:
        ok, f1 = match(pred, gt)
        for b, good in zip(pred, ok):
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   ec=BLUE if good else ORANGE, lw=0.35 if good else 0.6))
        sub = f'{len(pred)} box, F1@0.5 = {100 * f1:.0f}'
    ax.set_title(f'{title}\n{sub}', fontsize=6, color=INK, pad=2, linespacing=1.15)

h = [Rectangle((0, 0), 1, 1, fill=False, ec=c, lw=0.8) for c in (MAGENTA, BLUE, ORANGE)]
fig.legend(h, ['Nhãn thật', 'Box đúng (IoU ≥ 0.5)', 'Box thừa'], loc='lower center', ncol=3,
           frameon=False, fontsize=6, handlelength=1.2, handletextpad=0.4, columnspacing=1.2,
           borderaxespad=0.1)
fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.07, wspace=0.04)
fig.savefig(OUT, bbox_inches='tight', pad_inches=0.01)
print(sid, f'gain {100 * best[0]:.0f}', OUT)
