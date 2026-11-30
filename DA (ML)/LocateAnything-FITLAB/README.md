# Reproducing LocateAnything-3B on a 24 GB Turing GPU: Parallel Decoding, Evaluation Protocol and Cost

Research code to improve both the decoding and the weights of
[LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) (NVIDIA, arXiv:2605.27365).
Everything runs on a shared Quadro RTX 6000 24GB GPU (Turing, sm_75) at FITLAB.

**Research question:** why does parallel box decoding (`fast`, MTP) lose most to autoregressive
decoding (`slow`) on aligned layouts (OCR, documents, tables, shelves), and how can we close the gap?

> Model weights, datasets and run outputs are **not** in this repository: the NVIDIA license is
> non-commercial research only, with no redistribution of the weights. See [Setup](#setup).

## Course submission

**Đồ án môn Học Máy Ứng Dụng** · Khoa Công nghệ Thông tin, Trường Công nghệ Văn Lang,
Trường Đại học Văn Lang · Giảng viên hướng dẫn: ThS. Nguyễn Thái Anh

**Đề tài:** *Tự chưng cất và tinh chỉnh khối box cho giải mã song song trong mô hình định vị ngôn
ngữ thị giác LocateAnything-3B*

| Sinh viên thực hiện | MSSV |
| --- | --- |
| Nguyễn Thành Phong | 2474802010304 |
| Trần An Kỳ | 2474802010460 |
| Nguyễn Ngọc Hân | 2474802010533 |
| Nguyễn Hoàng Hải | 2474802010099 |

[Báo cáo (PDF)](docs/BaoCao_LocateAnything.pdf) · [Slide thuyết trình (PDF)](docs/Slide_LocateAnything.pdf)
· LaTeX sources and chart scripts: [`docs/`](docs/) · Live demo server: `scripts/demo_server.py`

![Khoảng cách giữa fast và slow trên một hóa đơn SROIE](docs/figs/real/qual_small.png)

*Hình 1 (báo cáo). Hóa đơn SROIE, giải mã greedy: fast gốc dừng sau 3 box trên 50 nhãn; fast sau
tự chưng cất C2 v2 đọc gần đủ hóa đơn (F1@0.5 chỉ xét box = 84), sát slow gốc (94). Đây là ảnh có
mức tăng lớn nhất trong các ảnh `bal` có 8 đến 60 nhãn, không phải ảnh điển hình.*

## Tóm tắt

LocateAnything-3B là mô hình ngôn ngữ thị giác sinh box theo khối song song. Ở chế độ **fast**,
mỗi box gồm 6 token được đoán trong một lượt forward nhờ multi-token prediction (MTP), nhanh hơn
chế độ tự hồi quy **slow** 2.2 đến 4.3 lần, nhưng thua slow rất xa trên hóa đơn, chữ trong cảnh và
tài liệu. Đồ án:

1. tái hiện mô hình trên GPU Turing 24 GB dùng chung (fp16 + SDPA thay bfloat16 + FlashAttention-2);
2. xây dựng giao thức đánh giá ghép cặp trên tập con cân bằng (`bal`) của năm bộ dữ liệu;
3. chỉ ra rằng khoảng cách chủ yếu đến từ **box thừa trên nền, box lặp và đối tượng bị bỏ sót**;
   box ghép lai giữa hai đối tượng chỉ chiếm dưới 1 điểm F1 (C5);
4. đề xuất **tự chưng cất** (C2): dùng câu trả lời slow của chính mô hình làm nhãn giả để huấn
   luyện LoRA cho luồng MTP, không cần nhãn người. Phiên bản v2 tăng F1@mIoU của fast trên
   HierText, DocLayNet và Dense200 lần lượt **+2.6, +4.6 và +5.7 điểm**, thu hẹp khoảng cách
   fast–slow trên DocLayNet từ 12.4 xuống 8.3 điểm, không giảm COCO khi giải mã greedy (lấy mẫu:
   −1.0 ± 1.0) và giữ nguyên Acc@0.5 của fast trên RefCOCOg;
5. báo cáo một kết quả âm cho head tọa độ phụ thuộc (C3) và đề xuất tinh chỉnh khối box theo bản
   nháp với LoRA có cổng (C3b).

## Mô hình gốc và ba chế độ giải mã

Ảnh được mã hóa bởi MoonViT, chiếu qua projector rồi vào bộ giải mã Qwen2.5. Mỗi box là một khối
6 token (`<box>`, x1, y1, x2, y2, `</box>`), tọa độ chuẩn hóa về [0, 1000], mỗi giá trị là một token.

| Chế độ | Cách giải mã |
| --- | --- |
| `slow` | Tự hồi quy (next-token prediction, NTP): mỗi lượt forward sinh một token |
| `fast` | MTP: đưa vào cửa sổ `[t, M, M, M, M, M]`, đọc ra cả khối 6 token trong một lượt; bốn tọa độ thực chất được đoán độc lập |
| `hybrid` | MTP, giải mã lại bằng NTP khi khối sai cú pháp hoặc tọa độ lưỡng lự (theo mã nguồn công bố: p < 0.9, có hơn 1 ứng viên tọa độ trong top-4 và độ trải > 60 bin) |

### Câu hỏi nghiên cứu

- **RQ1:** vì sao giải mã song song thua nặng nhất ở bố cục thẳng hàng: do tọa độ lệch vài bin,
  do box ghép lai hay do sinh sai tập box?
- **RQ2:** có thu hẹp được khoảng cách bằng huấn luyện nhẹ trên một GPU 24 GB, không cần nhãn mới
  và không làm giảm điểm trên COCO, RefCOCOg hay không?
- **RQ3:** sự phụ thuộc giữa bốn tọa độ của một box nên được mô hình hóa trong một head nhỏ hay
  bên trong mạng chính?

## Kết quả

Toàn bộ số liệu dưới đây lấy từ [báo cáo](docs/BaoCao_LocateAnything.pdf). Đơn vị F1@mIoU × 100.
Fast và hybrid lấy trung bình 3 seed giải mã, slow giải mã greedy.

### Tái hiện mô hình gốc (tập `bal`)

| Tập | fast | hybrid | slow | Bài báo gốc (f / h / s) | FB | Tốc độ |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| SROIE | 38.1 | 38.0 | **66.2** | 38.8 / 39.3 / 64.4 | 6% | 3.6× |
| HierText | 29.5 | 29.7 | **46.6** | 28.8 / 29.1 / 43.2 | 5% | 2.8× |
| DocLayNet | 67.1 | 77.5 | **79.5** | 67.2 / 77.7 / 80.4 | 25% | 3.2× |
| Dense200 | 47.9 | 62.2 | **65.4** | 46.8 / 61.3 / 61.5 | 27% | 4.3× |
| COCO | **77.7** | 77.2 | 77.4 | 52.2 / 54.7 / 55.1 | 18% | 2.2× |

FB: tỉ lệ khối hybrid giải mã lại. Tốc độ: fast so với slow trong cùng lần chạy; với HierText,
Dense200 và phần lớn SROIE, số đo lấy từ lượt chạy có offload một phần nên chỉ để tham khảo.
Bốn tập đầu lệch số của bài báo không quá 4 điểm. COCO cao hơn bài báo vì tập con 50 ảnh thiên về
ảnh ít đối tượng, nên không so được với toàn tập. So với fp32, 99.4 đến 99.7% cặp box có
IoU ≥ 0.95; đỉnh VRAM khi suy luận 7 đến 8 GB.

### Phân tích lỗi C5 (RQ1, tập `dev`)

Số điểm F1@0.5 mà fast lấy lại được nếu tỉ lệ lỗi của từng loại bằng slow (không cộng dồn):

| Tập | Chênh lệch slow − fast | Nền | Bỏ sót | Lệch vị trí | Ghép lai |
| --- | ---: | ---: | ---: | ---: | ---: |
| SROIE | 17.9 | 4.2 | **9.4** | 2.8 | 0.7 |
| HierText | 17.7 | **11.2** | 4.9 | 0.8 | 0.2 |
| DocLayNet | 8.6 | −0.1 | **7.8** | 0.4 | 0.3 |
| Dense200 | 36.4 | 8.7 | **22.9** | 1.4 | 0.1 |
| COCO | 2.1 | **3.1** | 0.0 | −0.2 | 0.0 |

- Box ghép lai chỉ chiếm 1.7 đến 3.2% dự đoán của fast và giải thích tối đa 0.7 điểm.
- Box lặp (IoU ≥ 0.8 với một box khác) chiếm 20.5% dự đoán fast trên HierText, 36% trên Dense200.
- Fast còn đọc sai chữ: F1@0.5 có xét nội dung chữ của fast / slow là 56.9 / 90.4 trên SROIE và
  36.5 / 63.6 trên HierText.
- Ở mức tọa độ (16 165 khối held-out), MTP và NTP chính xác như nhau ở x1 (56.8% lệch ≤ 1 bin).
  Sai số trung bình của MTP là 47.5 bin so với 20.2 của NTP, tức lỗi của MTP là bước nhảy xa sang
  đối tượng khác. Chấm lại bản nháp trong ±8 bin bằng NTP chỉ tăng tỉ lệ ≤ 1 bin từ 58.8 lên 60.4%.

### Tự chưng cất C2 (RQ2, tập `bal`, seed huấn luyện 0)

| Tập | fast gốc | fast C2 v1 | **fast C2 v2** | hybrid gốc | **hybrid C2 v2** | slow gốc | **slow C2 v2** | Khoảng cách gốc | **Khoảng cách C2 v2** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SROIE | 38.1 | 41.6 | 39.0 (+0.9) | 38.0 | 39.4 (+1.5) | 66.2 | 66.3 | 28.2 | 27.3 |
| HierText | 29.5 | 30.9 | 32.1 (+2.6) | 29.7 | 32.0 (+2.3) | 46.6 | 47.5 | 17.1 | 15.4 |
| DocLayNet | 67.1 | 73.3 | 71.6 (+4.6) | 77.5 | 80.2 (+2.7) | 79.5 | 79.9 | 12.4 | 8.3 |
| Dense200 | 47.9 | 43.8 | 53.6 (+5.7) | 62.2 | 60.3 (−1.8) | 65.4 | 64.6 | 17.5 | 11.0 |
| COCO | 77.7 | 70.8 | 76.7 (−1.0) | 77.2 | 78.1 (+0.8) | 77.4 | 78.1 | −0.3 | 1.4 |

Trong ngoặc là mức thay đổi của C2 v2 so với gốc, tính từ số chưa làm tròn. Khoảng cách là slow trừ
fast của cùng một mô hình, càng nhỏ càng tốt. Fast C2 v2 trên COCO: 76.7 ± 1.0.

- **Giải mã greedy:** fast C2 v2 trên COCO đạt 77.5 so với 77.3 của gốc (v1: 64.8); fast trên SROIE
  tăng từ 35.2 lên 39.5.
- **RefCOCOg** (400 câu, Acc@0.5): fast giữ nguyên 89.25 (mIoU 76.4 → 76.8); hybrid 91.17 → 90.42
  và slow 90.50 → 90.25, tức giảm 3 và 1 câu.
- Số lượt sinh chạm giới hạn 8192 token trên 2250 lượt giảm từ 37 (gốc) xuống 25 (v1: 90).
- **C2 v1 bị quên:** fast giảm 6.9 điểm trên COCO và 4.1 điểm trên Dense200; 21/200 lượt fast trên
  COCO lặp không kết thúc. Nhánh đối chứng dùng nhãn thật tăng mạnh trên SROIE (fast 61.5, +23.4)
  nhưng sụp trên HierText (18.0) và Dense200 (16.5), và cũng giảm 5.1 điểm trên COCO.
- **C2 v2** sửa ba điểm: nhãn giả cho cả COCO và tăng COCO lên khoảng 35% pool, chỉ huấn luyện
  2 epoch, chọn checkpoint chống quên trên ảnh COCO held-out (`scripts/c2_select.py`).

![Kết quả định tính trên một ảnh Dense200](docs/figs/real/qual_dense.png)

*Hình (báo cáo). Ảnh Dense200, giải mã greedy, F1@0.5 chỉ xét box. Từ trái sang: nhãn thật (54 box),
fast gốc (5 box, F1@0.5 = 10), fast C2 v2 (53 box, F1@0.5 = 97), slow gốc (2 box, F1@0.5 = 4).
Ảnh được chọn, không phải ảnh điển hình.*

### Head tọa độ C3 và tinh chỉnh khối box C3b (RQ3)

- **C3 (kết quả âm):** head nhỏ đoán tuần tự x1 → y1 → x2 → y2 trên trạng thái ẩn của mô hình đóng
  băng (124 040 khối từ 5022 ảnh). Trên 16 165 khối held-out, mIoU chỉ tăng từ 64.6 lên 65.2 (v1) và
  64.9 (v2); hit@0.95 giảm từ 13.4 xuống 13.0 và 13.1; mIoU trên COCO giảm 1.0 đến 1.2 điểm.
- **C3b:** một lượt forward bổ sung đưa bản nháp MTP vào lại đúng vị trí khối để đoán lại bốn tọa
  độ, với LoRA có cổng chỉ bật ở lượt này, nên slow và phần tự hồi quy của hybrid giữ nguyên như mô
  hình gốc. Huấn luyện 3 epoch (3.9 giờ, đỉnh 11.3 GB). Trên khối held-out (epoch 2), lượt tinh chỉnh
  sửa đúng 32% tọa độ bị hỏng kiểu box lân cận, 31% kiểu lệch ngẫu nhiên và giữ nguyên 62% tọa độ
  đúng. F1@mIoU fast greedy trên 40 ảnh held-out tăng 61.49 → 61.70 → 61.86 qua ba epoch. Chưa có
  đánh giá ghép cặp trên tập `bal`.

### Hạn chế

- Mỗi kết quả huấn luyện có một seed được đánh giá đầy đủ trên 50 ảnh mỗi bộ. Với C2 v2, chỉ seed 0
  qua bộ chọn checkpoint (trên 100 ảnh COCO held-out); seed 1 và 2 bị loại.
- Một lần đánh giá đầy đủ (2250 lượt sinh) mất khoảng 7 giờ trên GPU dùng chung; số đo tốc độ chỉ có
  ý nghĩa tương đối.
- Box-GRPO (C1) đã có mã nhưng chưa được chạy.

## Chi tiết huấn luyện C2

| Mục | Giá trị |
| --- | --- |
| Nhãn giả | Câu trả lời slow greedy của mô hình gốc trên 800 ảnh train OCR (795 hợp lệ, 7.9 giờ GPU) |
| Pool v1 | 800 ảnh SROIE / HierText / DocLayNet có nhãn giả + 200 ảnh COCO nhãn thật, tối đa 8 epoch, dừng sớm |
| Pool v2 | 217 / 217 / 218 / 348 ảnh (SROIE / HierText / DocLayNet / COCO), tất cả là nhãn giả, 2 epoch |
| Hàm mất mát | L = L_ntp + L_mtp, tối đa 64 khối mỗi ảnh |
| LoRA | r = 16, α = 32, dropout 0.05, trên q, k, v, o, gate, up, down; trọng số gốc đóng băng |
| Tối ưu | AdamW (weight decay 0), lr 1e-4 cosine, warmup 5%, tích lũy 16, fp16, ≤ 8192 token |
| Tài nguyên | Đỉnh 10.9 GB VRAM, 0.8 đến 2.5 giờ/epoch |

Cấu hình tương ứng: [`configs/c2_ocr.yaml`](configs/c2_ocr.yaml) (v1),
[`configs/c2_ocr_gt.yaml`](configs/c2_ocr_gt.yaml) (đối chứng nhãn thật),
[`configs/c2_v2.yaml`](configs/c2_v2.yaml) (v2), [`configs/c3b_refine.yaml`](configs/c3b_refine.yaml) (C3b).

## Evaluation protocol

- Data: Rex-Omni-EvalData — SROIE (receipts, ≈53 boxes/image), HierText (scene text, ≈44),
  DocLayNet (document layout, ≈16), Dense200 (dense scenes, ≈92) and COCO val2017 (≈7); metric
  F1@mIoU (mean F1 at IoU 0.50:0.05:0.95). Plus 400 RefCOCOg queries (Acc@0.5) as a forgetting check.
- Main subset `bal`: 50 images per dataset, stratified by box count with a fixed hash
  (`configs/subsets/*_bal50_s0.txt`). The C5 error analysis uses the earlier `dev` subset (first
  50 images of each `configs/subsets/*_dev*_s0.txt`, sorted by box count). Train and eval images
  are de-duplicated by file name, content hash and pixel match (`configs/splits/`).
- Sampling as in the paper: `temperature=0.7, top_p=0.9, repetition_penalty=1.1`, max 8192 tokens;
  seeds 0–2 (mean ± std) plus one greedy run.
- Every comparison is paired with the stock checkpoint: same machine, images and seeds; only the
  weights or the decoding change. No regression is allowed on COCO and RefCOCOg.
- Speed is decode time relative to `slow` in the same run; runs that share the GPU or use
  offload are not comparable for speed.

## Experiment codes

Configs, scripts and comments use these phase codes:

| Code | What | Where | Status |
| --- | --- | --- | --- |
| P0 | Smoke test of the Turing port (fp16 + SDPA vs. fp32) | `scripts/smoke_test.py`, `configs/smoke*.yaml` | done |
| P1 | Stock baseline, 3 modes × (seeds 0–2 + greedy) | `configs/p1_*.yaml` | done (report baseline table) |
| P2 | Repetition-penalty variants (decoding only) | `src/la/decoding/penalty.py`, `configs/p2_*.yaml` | exploratory, not in report |
| P3 | Verify MTP drafts against exact AR rows (decoding only) | `src/la/decoding/verify.py`, `configs/p3_*.yaml` | exploratory, not in report |
| P4 | LoRA training on official train data, box-order variants | `src/la/train/`, `configs/p4_*.yaml` | training code reused by C2/C3b; not in report |
| C1 | Box-GRPO on the `fast` policy | `src/la/train/grpo.py`, `scripts/train_grpo.py`, `configs/c1_doc.yaml` | code only, not run |
| C2 | AR → parallel self-distillation (v1, v2) with a GT-label control arm | `src/la/train/distill.py`, `scripts/c2_*.py`, `configs/c2_*.yaml` | **main result** |
| C3 | Dependent coordinate head (v1, v2) | `src/la/heads/`, `scripts/c3_*.py` | negative result |
| C3b | Draft-conditioned box refinement with gated LoRA | `src/la/train/gated_lora.py`, `src/la/decoding/refine.py`, `scripts/c3b_*.py` | trained, no paired `bal` eval yet |
| C5 | Error analysis by error type and by coordinate | `scripts/c5_analyze.py` | done (report) |
| C7 | Learned per-block decoding controller | `src/la/control/`, `scripts/c7_*.py`, `configs/c7_*.yaml` | exploratory, not in report |

## Repository layout

```text
src/la/                library (import as `la`)
  turing.py, model.py    load in fp16 + SDPA with the Turing patches, adapter merge, stock decoder
  offload.py             partial CPU offload of decoder layers when the shared GPU is short on VRAM
  config.py, schemas.py  eval config (YAML -> dataclasses) and shared record types
  parse.py, prompts.py, tokens.py, history.py, probes.py
                         answer parsing, task prompts, token ids, decode stats, fp16 probes
  decoding/              stock-equivalent decode loop, penalties (P2), verify (P3), C3b refine
  metrics/               LA/Rex-compatible F1@IoU, COCO FastEvaluate port, pointing, OCR text norm
  data/                  dataset registry, Rex-Omni eval loader, official train loaders, RefCOCOg, splits
  runner/                eval runner (resume, OOM/NO_VRAM handling), run dirs, seeding, GPU helpers
  train/                 LoRA, dual NTP+MTP SDPA mask, C2 distillation, C3b refine + gated LoRA, GRPO (C1)
  heads/                 C3 v1/v2 coordinate heads (negative result, kept for the report)
  control/               C7 learned decoding controller
scripts/
  smoke_test.py, eval.py, train.py, score.py, aggregate.py   main entry points
  c2_*.py, c3_*.py, c3b_*.py, c5_analyze.py, c7_*.py, train_grpo.py   per-experiment tools
  run_*.sh, queue.sh, side_worker.sh, c2_watchdog.sh, chain_hooks/    launchers for the shared GPU
  download_*.sh, check_data.py, build_subsets.py, build_refcocog_subset.py   data and weights
  colab_pack.py, colab/  pack a training run and train it on a Colab VM
  demo_server.py, demo_static/   live web demo (stock checkpoint, stdlib HTTP server)
configs/               one YAML per experiment
  subsets/               fixed eval subsets (mini / dev / bal, stratified, seed 0)
  splits/                train/eval split files, train-eval overlap and pixel-duplicate lists
env/                   requirements and lock files, setup_venv.sh, fitlab.env (paths), download notes
docs/                  LaTeX report and Beamer slides (sources + PDFs)
  figs/                  TikZ figures, charts (make_charts.py) and real qualitative examples
```

Code comments refer to internal design notes (`SPEC`, `data.md`, `turing.md`, `decoding.md`,
`training.md`, `notes/design/`) and to `results/`; these are not part of the repository.

## Setup

1. **Python environment.** The experiments ran with Python 3.12, torch 2.10.0 + cu128,
   torchvision 0.25.0, transformers 4.57.1, peft 0.21.2 (lock file:
   `env/requirements-lock-coder-2474802010304.txt`). `env/setup_venv.sh` builds a Python 3.11 venv
   in `.venv` in stages (`base`, `torch`, `post`), or a Python 3.12 venv fully offline from
   pre-downloaded wheels with `offline312`; see the `env/requirements-*.txt` files.
2. `source env/fitlab.env` sets `SHARED` (repo root), `LA_MODEL_DIR`, `DATA_DIR`, `HF_HOME`,
   offline Hugging Face mode, activates the venv and adds `src/` to `PYTHONPATH`.
3. **Weights:** `bash scripts/download_weights.sh "$LA_MODEL_DIR"` (or download
   `nvidia/LocateAnything-3B` from Hugging Face into `models/`). Pass the destination explicitly:
   the default path is FITLAB-specific.
4. **Data** (into `$DATA_DIR`): eval images `bash scripts/download_data.sh`, RefCOCOg
   `bash scripts/download_refcocog.sh`, official train splits `bash scripts/download_train_data.sh`;
   then `python scripts/check_data.py`. Details: `env/MAC_DOWNLOAD_DATA.md`.

Turing rules: never bfloat16, flash-attn, `la_flash` or MagiAttention. Load with
`torch.float16` and PyTorch SDPA (`la.turing` applies the patches).

## Common commands

```bash
source env/fitlab.env
python scripts/smoke_test.py --config configs/smoke.yaml           # P0: fp16 port vs. fp32
python scripts/eval.py --config configs/p1_bal.yaml --estimate     # time / VRAM estimate
bash scripts/run_eval.sh configs/p1_bal.yaml                       # eval in tmux (waits for VRAM, resumable)
python scripts/score.py --run-dir RUN_DIR                          # rescore a run offline
python scripts/aggregate.py --runs RUN_DIR [...] --out results/NAME.md   # results tables
python scripts/train.py --config configs/c2_v2.yaml --estimate     # training estimate
bash scripts/run_c2_chain.sh                                       # C2 chain: pseudo labels, train, select, eval
python scripts/c5_analyze.py --runs RUN_DIR [...]                  # C5 error analysis (CPU)
python scripts/demo_server.py --port 8780                          # live demo
```

Report figures: `python docs/figs/make_charts.py` writes the chart PDFs (numbers are embedded);
`PYTHONPATH=src python docs/figs/make_qual_small.py docs/figs/real/qual_small.png` redraws
Figure 1 and needs the P1 and C2 v2 run outputs in `runs/`.

## License

Code in this repository: research use. The LocateAnything-3B weights and model code are under
NVIDIA's license (non-commercial research only) and are not redistributed here.

Nhóm cảm ơn Trường Đại học Văn Lang đã cung cấp hạ tầng tính toán FITLAB.

