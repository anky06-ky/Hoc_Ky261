"""Live web demo: LocateAnything-3B (stock checkpoint) on the shared Turing GPU.

Stdlib HTTP server (no gradio). One model in fp16, one generation at a time (global lock).
Offloads decoder layers when the GPU has little free memory (same numerics, slower).

    source env/fitlab.env
    PYTHONPATH=src .venv312/bin/python scripts/demo_server.py --port 8780
    # open https://<workspace>/proxy/8780/  (all URLs in the page are relative)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from la.parse import parse_answer  # noqa: E402
from la.prompts import build_prompt  # noqa: E402
from la.schemas import GenParams  # noqa: E402

STATIC = Path(__file__).resolve().parent / "demo_static" / "index.html"
BAL_PREDS = ROOT / "runs/coder-2474802010304/20261029-1923_p1_bal/preds.jsonl"
# The ten images shown in the offline demo: a hard case for fast and a typical one per dataset.
PRESET_IDS = {
    "SROIE": ["sroie/X51005568887.jpg", "sroie/X51007391390.jpg"],
    "HierText": ["hiertext/6cc23a79f96770ee.jpg", "hiertext/a13413c321f8d129.jpg"],
    "DocLayNet": ["doclaynet/afd86588609b427dafd3f86892aa566fe4b38c6134fd2d5f45ee0cc6f14db31e.png",
                  "doclaynet/09283c47872097a2a243cc72de05fd89280e68ac4c0bf8b1b87276885aee7bae.png"],
    "Dense200": ["dense200/depositphotos_231238914-stock-photo-wide-selection-of-potato-chips.jpeg",
                 "dense200/steel beams.png"],
    "COCO": ["coco/val2017/000000383842.jpg", "coco/val2017/000000474293.jpg"],
}
SHORT_SIDE = {"COCO": 840}          # as in configs/p1_bal.yaml
MAX_UPLOAD_SIDE = 2400

STATE = {"status": "loading", "detail": "Đang nạp model…", "load_s": None, "offload": None}
LOCK = threading.Lock()
HANDLE = None
PRESETS: dict[str, dict] = {}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_presets() -> None:
    from la.data.registry import load_dataset
    prompts = {}
    if BAL_PREDS.exists():
        for line in open(BAL_PREDS):
            r = json.loads(line)
            if r["mode"] == "slow" and r["greedy"]:
                prompts[r["sample_id"]] = r["prompt"]
    for ds, ids in PRESET_IDS.items():
        try:
            by_id = {s.sample_id: s for s in load_dataset(ds, "bal")}
        except Exception as e:  # dataset missing on this machine
            log("preset", ds, "skipped:", e)
            continue
        for i, sid in enumerate(ids):
            s = by_id.get(sid)
            if s is None:
                continue
            key = f"{ds}-{i}"
            prompt = prompts.get(sid) or build_prompt(s.task, s.categories)
            gt = [list(g.xyxy) for g in s.gt if g.kind == "box" and not g.ignore and g.xyxy]
            PRESETS[key] = {"key": key, "dataset": ds, "sample": s, "prompt": prompt,
                            "gt": [[b[0] / s.width, b[1] / s.height, b[2] / s.width, b[3] / s.height] for b in gt],
                            "wh": [s.width, s.height]}
    log(f"{len(PRESETS)} preset images")


def load_model_bg(args) -> None:
    global HANDLE
    try:
        import torch
        from la.model import load_model
        from la.offload import free_gpu_mb
        from la.turing import TuringPatches
        if args.device == "cpu":
            torch.set_num_threads(args.threads)
            STATE["detail"] = "Đang nạp model lên CPU (float32)…"
            t0 = time.perf_counter()
            HANDLE = load_model(os.environ["LA_MODEL_DIR"], "float32", device="cpu")
            STATE["load_s"] = round(time.perf_counter() - t0, 1)
            STATE["status"] = "ready"
            STATE["detail"] = f"Sẵn sàng · CPU float32 · {args.threads} luồng (chậm, không dùng GPU)"
            log("model ready on CPU in", STATE["load_s"], "s")
            return
        patches = TuringPatches.from_any({"vit_sdpa": True, "slice_lm_head": True, "share_rope": True,
                                          "fp32_residual": False, "fp32_mlp_layers": []})
        budget = None
        if args.offload:
            # Small footprint (~3 GB), but ~0.9 s per forward: every decoder layer streams over PCIe.
            need_mb = 1418 + 300 + args.offload_reserve_gb * 1024 + 300
            while (free := free_gpu_mb()) is not None and free < need_mb:
                STATE["detail"] = f"Đang chờ GPU trống: còn {free / 1024:.1f} GB, cần {need_mb / 1024:.1f} GB"
                time.sleep(20)
            budget = args.gpu_budget_gb or (free - 300) / 1024
        need_gb = args.resident_need_gb

        def wait_vram():
            # Weights are in RAM here; wait until the shared GPU has room for a resident fp16 copy.
            while (free := free_gpu_mb()) is not None and free < need_gb * 1024:
                STATE["detail"] = (f"Model đã nạp vào RAM, đang chờ GPU trống: còn {free / 1024:.1f} GB, "
                                   f"cần {need_gb:.1f} GB (GPU dùng chung)")
                time.sleep(15)
            STATE["detail"] = "Đang chuyển model lên GPU…"

        STATE["detail"] = "Đang nạp model từ ổ đĩa (khoảng 3 phút)…"
        t0 = time.perf_counter()
        HANDLE = load_model(os.environ["LA_MODEL_DIR"], "float16", patches=patches,
                            gpu_budget_gb=budget, offload_reserve_gb=args.offload_reserve_gb,
                            before_place=None if budget else wait_vram)
        STATE["load_s"] = round(time.perf_counter() - t0, 1)
        rep = HANDLE.backend_report or {}
        off = rep.get("offload")
        STATE["offload"] = off if off else None
        STATE["status"] = "ready"
        STATE["detail"] = (f"Sẵn sàng · fp16 · {torch.cuda.get_device_name(0)}"
                           + (" · offload một phần (chậm hơn)" if budget else ""))
        log("model ready in", STATE["load_s"], "s; offload:", off)
    except Exception as e:
        traceback.print_exc()
        STATE["status"] = "error"
        STATE["detail"] = f"Không nạp được model: {type(e).__name__}: {e}"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def match(pred, gt, thr=0.5):
    used, ok = set(), []
    for p in pred:
        best, bj = thr, -1
        for j, g in enumerate(gt):
            if j not in used:
                v = iou(p, g)
                if v >= best:
                    best, bj = v, j
        ok.append(bj >= 0)
        if bj >= 0:
            used.add(bj)
    tp = sum(ok)
    return ok, (2 * tp / (len(pred) + len(gt)) if (pred or gt) else 1.0)


def run(req: dict) -> dict:
    import torch
    from PIL import Image
    from la.model import StockDecoder, run_one
    mode = req.get("mode", "hybrid")
    if mode not in ("fast", "hybrid", "slow"):
        raise ValueError("mode phải là fast, hybrid hoặc slow")
    preset = PRESETS.get(req.get("preset") or "")
    short_side, orig_wh, gt = None, None, None
    if preset:
        from la.data.images import load_image
        s = preset["sample"]
        image = load_image(s, in_token_limit=HANDLE.in_token_limit)
        orig_wh = (s.width, s.height)
        short_side = SHORT_SIDE.get(preset["dataset"])
        gt = preset["gt"]
    else:
        data = req.get("image") or ""
        if "," in data:
            data = data.split(",", 1)[1]
        image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        if max(image.size) > MAX_UPLOAD_SIDE:
            k = MAX_UPLOAD_SIDE / max(image.size)
            image = image.resize((round(image.width * k), round(image.height * k)), Image.BICUBIC)
    prompt = (req.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Thiếu prompt")
    greedy = bool(req.get("greedy", True))
    max_new = int(min(8192, max(64, int(req.get("max_new_tokens", 4096)))))
    gen = GenParams(mode=mode, temperature=0.0 if greedy else 0.7, top_p=0.9,  # greedy keeps top_p as in configs (la.config)
                    repetition_penalty=1.1, max_new_tokens=max_new)
    cuda = torch.cuda.is_available() and str(HANDLE.device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with StockDecoder() as dec:
        inputs, raw, parsed = run_one(HANDLE, dec, image, prompt, gen, seed=0 if not greedy else None,
                                      short_side=short_side, orig_wh=orig_wh)
    W, H = inputs.image_wh
    boxes, labels, points = [], [], []
    for it in parsed.items:
        if it.kind == "box" and it.xyxy:
            b = it.xyxy
            boxes.append([b[0] / W, b[1] / H, b[2] / W, b[3] / H]); labels.append(it.label)
        elif it.kind == "point" and it.xy:
            points.append({"xy": [it.xy[0] / W, it.xy[1] / H], "label": it.label})
    out = {"mode": mode, "boxes": boxes, "labels": labels, "points": points,
           "raw": raw.text, "terminated": raw.terminated,
           "n_tokens": len(raw.new_token_ids), "n_forward": raw.stats.n_forward,
           "n_ar": raw.stats.n_ar_forward, "switch_to_ar": raw.stats.switch_to_ar,
           "t_generate_s": round(raw.t_generate_s, 2), "t_prefill_s": raw.t_prefill_s,
           "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
           "device": str(HANDLE.device),
           "image_wh": [W, H], "prompt": prompt}
    if gt is not None:
        ok, f1 = match(boxes, gt)
        out["ok"], out["f1"] = ok, round(100 * f1, 1)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "LADemo/1"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1] if self.path != "/" else ""
        q = dict(p.split("=", 1) for p in self.path.split("?", 1)[1].split("&") if "=" in p) if "?" in self.path else {}
        if path in ("", "index.html"):
            return self._send(200, STATIC.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        if path == "status":
            return self._send(200, {**STATE, "busy": LOCK.locked()})
        if path == "presets":
            return self._send(200, [{k: v for k, v in p.items() if k != "sample"} for p in PRESETS.values()])
        if path == "img":
            p = PRESETS.get(q.get("key", ""))
            if not p:
                return self._send(404, {"error": "không có ảnh"})
            from PIL import Image
            im = Image.open(p["sample"].image_path).convert("RGB")
            k = min(1.0, 1400 / max(im.size))
            if k < 1:
                im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
            return self._send(200, buf.getvalue(), "image/jpeg")
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("run"):
            return self._send(404, {"error": "not found"})
        if STATE["status"] != "ready":
            return self._send(503, {"error": STATE["detail"]})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 40 * 2**20:
                return self._send(413, {"error": "Ảnh quá lớn (tối đa 40 MB)"})
            req = json.loads(self.rfile.read(n) or b"{}")
            with LOCK:
                t0 = time.perf_counter()
                out = run(req)
                log(f"run {req.get('preset') or 'upload'} {out['mode']}: {len(out['boxes'])} boxes, "
                    f"{out['n_forward']} fwd, {time.perf_counter() - t0:.1f}s")
            return self._send(200, out)
        except Exception as e:
            traceback.print_exc()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            msg = str(e)
            if "out of memory" in msg.lower():
                msg = "GPU hết bộ nhớ (GPU đang dùng chung). Thử ảnh nhỏ hơn hoặc chờ một lúc."
            return self._send(500, {"error": msg})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--gpu-budget-gb", type=float, default=None,
                    help="force offload to this budget; default: auto from free GPU memory")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                    help="cpu: float32 on CPU, for when the shared GPU is full (slow)")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--offload", action="store_true",
                    help="offload decoder layers to RAM (fits ~3 GB of VRAM, much slower)")
    ap.add_argument("--resident-need-gb", type=float, default=8.5,
                    help="free VRAM to wait for before moving the fp16 weights to the GPU")
    ap.add_argument("--offload-reserve-gb", type=float, default=1.0)
    args = ap.parse_args()
    for k in ("LA_MODEL_DIR", "DATA_DIR"):
        if k not in os.environ:
            sys.exit(f"{k} not set: source env/fitlab.env first")
    load_presets()
    threading.Thread(target=load_model_bg, args=(args,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    log(f"serving on http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
