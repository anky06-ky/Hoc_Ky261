# Eval and training data: download commands

**Who runs these:** Phong, by hand, because most files are larger than
~200 MB. Phong may run them **directly on FITLAB** (preferred now: measured ~3-4 MB/s
to huggingface.co) or on the Mac (then iDragonCloud syncs to FITLAB). Either way, **extract
on FITLAB**, never on the Mac: Dense200 has 6 non-ASCII file names that macOS/iCloud can
Unicode-normalise or mangle (data.md §1.6).

Ground truth is Rex-Omni's packaged eval set (`Mountchicken/Rex-Omni-EvalData`), pinned to
revision `daff862ba483f56ccaba9af5a12e118a9372ede8` (data.md §0, §1). The loaders in
`src/la/data/` expect this layout (`$DATA_DIR` = `$SHARED/datasets`):

```
$DATA_DIR/<Name>/_annotations/box_eval/<Name>.jsonl      # Dense200 also: point_eval/Dense200.jsonl
$DATA_DIR/<Name>/<image_path from the JSONL>             # e.g. SROIE/sroie/X5100....jpg, COCO/coco/val2017/....jpg
$DATA_DIR/<Name>/_cache/sizes.json                       # written by scripts/check_data.py
$DATA_DIR/<Name>/official/...                            # P4 official train data (optional, section 4)
```

Already done (2026-10-17): the six annotation JSONL files (1-12 MB) are in place under
`datasets/*/_annotations/`. Their sha256 match the pinned revision (`la.data.registry.JSONL_SHA256`),
and the committed subset files in `configs/subsets/` were built from them. Only the images
are missing.

## 1. Size table

Times are rough: 3.5 MB/s (FITLAB to huggingface.co, measured) and 0.5 MB/s (the slow
case, measured to pythonhosted). The COCO host speed is unknown.

| What | File | Bytes | ~Time 3.5 MB/s | ~Time 0.5 MB/s | Needed for |
|---|---|---|---|---|---|
| SROIE eval images | `sroie.tar.gz` | 171,521,153 | 1 min | 6 min | P0-P3 |
| Dense200 eval images | `dense200.tar.gz` | 104,949,216 | 0.5 min | 4 min | P0-P3 |
| HierText val images | `hiertext.tar.gz` | 576,963,955 | 3 min | 20 min | P0-P3 |
| DocLayNet val images | `doclaynet.tar.gz` | 2,247,156,915 | 11 min | 75 min | P0-P3 |
| COCO val2017 images | `val2017.zip` (cocodataset.org) | 815,585,330 | 4 min | 27 min | P0-P3 |
| COCO annotations | `annotations_trainval2017.zip` | 252,907,541 | 1.2 min | 8 min | COCO scorer (val), P4 COCO train |
| HierText val GT (official, cross-check only) | `validation.jsonl.gz` | ~12,274,736 | - | - | optional |
| **Eval total** | | **~4.17 GB** | **~20 min** | **~2.3 h** | |
| P4: SROIE train parquet | `jsdnrs/ICDAR2019-SROIE` `data/train-00000-of-00001.parquet` | 318,620,215 | 1.5 min | 11 min | P4 official_train |
| P4: HierText train GT | `gt/train.jsonl.gz` (GitHub) | 59,214,216 | - | 2 min | P4 official_train |
| P4: HierText train images | `ocr/train.tgz` (Open Images S3) | 2,798,458,845 | 13 min | 93 min | P4 official_train |
| P4: DocLayNet train, 2 smallest shards (~4.8k pages) | `docling-project/DocLayNet-v1.1` `data/train-0000{8,9}-of-00029-*.parquet` | 1,292,749,254 | 6 min | 43 min | P4 official_train |
| P4: COCO train2017 sample (~2k images, ~160 KB each) | individual `coco_url`s | ~320,000,000 | - | ~11 min | P4 official_train |
| **P4 optional total** | | **~4.8 GB** | | | |

Disk: `$DATA_DIR` is on NFS (`/export/users/1165521`). Tarballs can be deleted after
extraction and verification.

## 2. Eval data, run on FITLAB directly (preferred)

Resumable `curl` with size and sha256 checks, the same approach as `scripts/download_weights.sh`.
Run inside `tmux new -s la-data` because the whole set takes ~20+ minutes.

```bash
source /export/users/1165521/iDragonCloud/NVIDIALOCATEANYTHING/env/fitlab.env
REV=daff862ba483f56ccaba9af5a12e118a9372ede8
REX=https://huggingface.co/datasets/Mountchicken/Rex-Omni-EvalData/resolve/$REV
# get URL OUT SIZE [SHA256]
get() {
  mkdir -p "$(dirname "$2")"
  for i in 1 2 3 4 5 6 7 8; do
    curl -fL --retry 5 --retry-delay 10 -C - -o "$2" "$1" && break; echo "retry $i: $2"; sleep 20
  done
  [ "$(stat -c %s "$2")" = "$3" ] || { echo "SIZE MISMATCH $2"; return 1; }
  if [ -n "$4" ]; then
    [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$4" ] && echo "ok $2" || { echo "SHA MISMATCH $2"; return 1; }
  else echo "ok (size) $2"; fi
}

get $REX/sroie.tar.gz     "$DATA_DIR/SROIE/sroie.tar.gz"         171521153  a927dc74adea8b893e392a154c4481ed7b614c9bf9e82d65abcd02496fa77c7b
get $REX/dense200.tar.gz  "$DATA_DIR/Dense200/dense200.tar.gz"   104949216  c1afb5d2a07a6ed0d69a4c429a4bff868f1a61f86cd090a488a9f9cbfd2b3e5f
get $REX/hiertext.tar.gz  "$DATA_DIR/HierText/hiertext.tar.gz"   576963955  9e21d32dbd23f4d261ba7982f2b07ee515cef6d76016acb7313848c66d2ccfeb
get $REX/doclaynet.tar.gz "$DATA_DIR/DocLayNet/doclaynet.tar.gz" 2247156915 1fe71278c4cd8b8ddd64680b78b5294290ea5dc12a6e0719d8dc16fde0d06960
get http://images.cocodataset.org/zips/val2017.zip "$DATA_DIR/COCO/val2017.zip" 815585330
get http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
    "$DATA_DIR/COCO/annotations_trainval2017.zip" 252907541
# optional, cross-check only (12 MB):
curl -fL -o "$DATA_DIR/HierText/validation.jsonl.gz" \
  https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/validation.jsonl.gz
```

If the annotation JSONL files ever need to be fetched again (they are already in place):

```bash
for p in SROIE/box_eval/SROIE HierText/box_eval/HierText DocLayNet/box_eval/DocLayNet \
         Dense200/box_eval/Dense200 Dense200/point_eval/Dense200 COCO/box_eval/COCO; do
  name=${p%%/*}; rel=_annotations/${p#*/}.jsonl
  curl -fL -o "$DATA_DIR/$name/$rel" --create-dirs "$REX/$rel"
done
```

## 3. Eval data, run on the Mac instead (then wait for the sync)

```bash
ROOT=~/iDragonCloud/NVIDIALOCATEANYTHING      # adjust to the real Mac path
pip install -U "huggingface_hub[cli]"
REX=Mountchicken/Rex-Omni-EvalData
REV=daff862ba483f56ccaba9af5a12e118a9372ede8

hf download $REX --repo-type dataset --revision $REV \
  --include "sroie.tar.gz" "_annotations/box_eval/SROIE.jsonl" --local-dir "$ROOT/datasets/SROIE"
hf download $REX --repo-type dataset --revision $REV \
  --include "hiertext.tar.gz" "_annotations/box_eval/HierText.jsonl" --local-dir "$ROOT/datasets/HierText"
hf download $REX --repo-type dataset --revision $REV \
  --include "dense200.tar.gz" "_annotations/box_eval/Dense200.jsonl" "_annotations/point_eval/Dense200.jsonl" \
  --local-dir "$ROOT/datasets/Dense200"
hf download $REX --repo-type dataset --revision $REV \
  --include "doclaynet.tar.gz" "_annotations/box_eval/DocLayNet.jsonl" --local-dir "$ROOT/datasets/DocLayNet"
mkdir -p "$ROOT/datasets/COCO"
curl -L -C - -o "$ROOT/datasets/COCO/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
curl -L -C - -o "$ROOT/datasets/COCO/annotations_trainval2017.zip" \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip
hf download $REX --repo-type dataset --revision $REV \
  --include "_annotations/box_eval/COCO.jsonl" --local-dir "$ROOT/datasets/COCO"
```

Copy tarballs only; do not extract on the Mac. On FITLAB, check `sha256sum` against the
values in section 2 before extracting.

## 4. Extract and verify (always on FITLAB)

```bash
source /export/users/1165521/iDragonCloud/NVIDIALOCATEANYTHING/env/fitlab.env
cd "$DATA_DIR/SROIE"     && tar -xzf sroie.tar.gz       # -> sroie/*.jpg
cd "$DATA_DIR/HierText"  && tar -xzf hiertext.tar.gz    # -> hiertext/*.jpg
cd "$DATA_DIR/Dense200"  && tar -xzf dense200.tar.gz    # -> dense200/*  (6 non-ASCII names)
cd "$DATA_DIR/DocLayNet" && tar -xzf doclaynet.tar.gz   # -> doclaynet/*.png
cd "$DATA_DIR/COCO" && mkdir -p coco && unzip -q val2017.zip -d coco \
  && unzip -q -j annotations_trainval2017.zip annotations/instances_val2017.json -d coco

cd "$SHARED"
python scripts/check_data.py --json "$DATA_DIR/check_data.json"
#   expects 360 / 1723 / 6480 / 200 / 4952 / 200 rows, 0 missing images, Dense200 non-ASCII
#   names resolved; fills $DATA_DIR/<Name>/_cache/sizes.json; reports EXIF-rotated images (R20).
python scripts/build_subsets.py --check          # committed subsets still match the JSONL
python scripts/check_data.py --datasets SROIE HierText DocLayNet Dense200 COCO --split-content
#   optional: hashes image bytes to confirm the rex_internal P4 splits have no duplicate images
#   across train/heldout/test (reads every image once; slow on NFS for DocLayNet).
```

After `check_data.py` passes, the tarballs and zips can be deleted.

## 5. P4 official train data (optional)

Only for `source: official_train` in the P4 configs. `rex_internal` needs no download.
Run on FITLAB inside `tmux new -s la-data-p4`. These need `pyarrow` for parquet
(small wheel, can be installed directly): `pip install pyarrow`.

```bash
source /export/users/1165521/iDragonCloud/NVIDIALOCATEANYTHING/env/fitlab.env
# define get() exactly as in section 2 first
HF=https://huggingface.co/datasets

# SROIE: 626 train receipts, HF parquet mirror (images embedded; boxes already xyxy). 319 MB
get $HF/jsdnrs/ICDAR2019-SROIE/resolve/main/data/train-00000-of-00001.parquet \
    "$DATA_DIR/SROIE/official/data/train-00000-of-00001.parquet" 318620215 \
    b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887

# HierText train: GT 59 MB + images 2.80 GB
get https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/train.jsonl.gz \
    "$DATA_DIR/HierText/official/gt/train.jsonl.gz" 59214216
get https://open-images-dataset.s3.amazonaws.com/ocr/train.tgz \
    "$DATA_DIR/HierText/official/train.tgz" 2798458845
cd "$DATA_DIR/HierText/official" && tar -xzf train.tgz && ls | head
#   the loader expects $DATA_DIR/HierText/official/train/<image_id>.jpg; rename the extracted
#   folder to `train` if the archive uses another name.

# DocLayNet train: the two smallest shards (~2.4k pages each). 1.29 GB
D=$HF/docling-project/DocLayNet-v1.1/resolve/main/data
get $D/train-00008-of-00029-7d6b032c388628f8.parquet \
    "$DATA_DIR/DocLayNet/official/data/train-00008-of-00029-7d6b032c388628f8.parquet" 650710858 \
    5fcced44ad96b74fc25f9693ea5a672bab747cf383d9c48d44bb1c5e2d76608a
get $D/train-00009-of-00029-61c4eb9051a045c6.parquet \
    "$DATA_DIR/DocLayNet/official/data/train-00009-of-00029-61c4eb9051a045c6.parquet" 642038396 \
    4ca6084ae3dc600de200faa7f3016f4c8c6eafedd6c6deec0b282bb4e5ab8b1b

# COCO train2017: annotations come from the same zip as val (section 2); ~2k images by URL.
mkdir -p "$DATA_DIR/COCO/official/annotations" "$DATA_DIR/COCO/official/train2017"
unzip -q -j "$DATA_DIR/COCO/annotations_trainval2017.zip" annotations/instances_train2017.json \
  -d "$DATA_DIR/COCO/official/annotations"
cd "$SHARED" && PYTHONPATH=src python -c "from la.data.official import write_coco_url_list as w; \
print(w('$DATA_DIR/COCO/official/annotations/instances_train2017.json', \
'$DATA_DIR/COCO/official/train2017_urls.txt', n=2000, seed=0))"
cd "$DATA_DIR/COCO/official/train2017" && \
  xargs -P 8 -n 1 curl -fsSLO --retry 5 < ../train2017_urls.txt; ls | wc -l   # expect 2000
```

Parquet images are extracted on first load to `$DATA_DIR/<Name>/official/images/`. Then
build and commit the split files:

```bash
cd "$SHARED"
python scripts/build_subsets.py --skip-subsets --splits official_train \
  --datasets SROIE HierText DocLayNet COCO
#   writes configs/splits/<Name>_official_train_s0.json; official images whose key matches a
#   Rex eval image are dropped (count in "dropped_eval_overlap"); test = the dev subset.
```

Licenses: SROIE research-only (CC BY 4.0 on the mirror); HierText annotations CC BY-SA 4.0,
images CC BY 2.0; DocLayNet CDLA-Permissive-1.0; COCO annotations CC BY 4.0, images under
Flickr terms. Do not redistribute any of them.
