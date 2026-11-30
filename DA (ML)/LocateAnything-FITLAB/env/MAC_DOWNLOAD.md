# Commands to run on the Mac (large files; FITLAB network is too slow)

> Superseded 2026-10-18: everything is now downloaded directly on FITLAB
> (`scripts/download_train_data.sh`). Kept for reference only.

Set `ROOT` to this project folder inside iDragonCloud on the Mac:

```bash
ROOT=~/iDragonCloud/NVIDIALOCATEANYTHING   # adjust to the real Mac path
```

## 1. Model weights (~7-14 GB)

```bash
pip install -U "huggingface_hub[cli]"
hf download nvidia/LocateAnything-3B --local-dir "$ROOT/models/LocateAnything-3B"
```

## 2. torch + torchvision wheels for FITLAB (Linux x86_64, glibc 2.43, Python 3.11, CUDA 12.8)

```bash
mkdir -p "$ROOT/wheels"
pip download torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 \
  --platform manylinux_2_27_x86_64 --platform manylinux_2_17_x86_64 \
  --python-version 3.11 --implementation cp --abi cp311 \
  --only-binary=:all: -d "$ROOT/wheels"
```

This pulls torch plus its nvidia-* / triton dependencies (~3-4 GB total).

## After sync finishes (on FITLAB)

```bash
bash env/setup_venv.sh torch
bash env/setup_venv.sh post
bash scripts/env_check.sh
```

## 3. Full offline wheel set for coder-2474802010304 (no internet; system Python 3.12, glibc 2.39)

This machine cannot reach PyPI at all, so the small packages come from the Mac too (~3.5-4.5 GB in total, mostly torch + nvidia-*).

```bash
mkdir -p "$ROOT/wheels/py312"
pip download -r "$ROOT/env/requirements-offline-py312.txt" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 \
  --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
  --platform manylinux2010_x86_64 --platform manylinux1_x86_64 --platform any \
  --python-version 3.12 --implementation cp --abi cp312 --abi abi3 --abi none \
  --only-binary=:all: -d "$ROOT/wheels/py312"
```

After sync finishes (on coder-2474802010304):

```bash
bash env/setup_venv.sh offline312
source env/fitlab.env && python -c "import torch; print(torch.cuda.get_device_capability())"   # (7, 5)
```

## 4. Official train splits for P4 training (C1-C3)

Layouts match `src/la/data/official.py` (`$DATA_DIR/<name>/official/...`). Eval images
that also sit in a train split are dropped at load time (`eval_overlap_keys`).
Total ~30 GB without SKU110K (~45 GB with it); check free space on the Mac first.
Sources and HF file names verified 2026-10-18.

```bash
D="$ROOT/datasets"
pip install -U "huggingface_hub[cli]"
```

### 4.1 SROIE (626 trainval receipts, 0.3 GB)

```bash
hf download jsdnrs/ICDAR2019-SROIE --repo-type dataset \
  --include "data/train-*.parquet" --local-dir "$D/SROIE/official"
```

### 4.2 HierText train (8,281 images, a few GB)

Ground truth from the (archived) GitHub repo, images from the public Open Images bucket:

```bash
mkdir -p "$D/HierText/official/gt"
git clone --depth 1 https://github.com/google-research-datasets/hiertext.git /tmp/hiertext
cp /tmp/hiertext/gt/train.jsonl.gz "$D/HierText/official/gt/"
# keep it gzipped: the loader reads train.jsonl.gz directly
cd "$D/HierText/official"
aws s3 --no-sign-request cp s3://open-images-dataset/ocr/train.tgz .   # brew install awscli
# without awscli: curl -L -C - -O https://open-images-dataset.s3.amazonaws.com/ocr/train.tgz
tar -xzf train.tgz && rm train.tgz          # -> train/<image_id>.jpg
```

### 4.3 DocLayNet train (parquet shards; take a subset)

The train split is 29 shards, 27.4 GB in total (~0.95 GB each). Start with 8 shards (~7.6 GB):

```bash
hf download docling-project/DocLayNet-v1.1 --repo-type dataset \
  --include "data/train-0000[0-7]-*.parquet" --local-dir "$D/DocLayNet/official"
```

(Fallback if the HF repo is gone: the original 28 GiB zip,
https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip
— needs a new loader.)

### 4.4 COCO train2017 (118k images, ~18 GB)

Needed for the COCO-only protocol of the paper ablations (Table 6). Annotations are
already on FITLAB (`datasets/COCO/annotations_trainval2017.zip`); only images are missing.

```bash
mkdir -p "$D/COCO/official" && cd "$D/COCO/official"
curl -L -C - -O http://images.cocodataset.org/zips/train2017.zip
unzip -q train2017.zip && rm train2017.zip   # -> train2017/*.jpg
```

### 4.5 (Optional) SKU110K, dense shelves (~13.6 GB)

Dense-layout training data (paper Stage 4 uses it). No loader yet; download only if C1/C2
show gains on Dense200. Academic, non-commercial use only.

```bash
mkdir -p "$D/SKU110K/official" && cd "$D/SKU110K/official"
curl -L -C - -O http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz
tar -xzf SKU110K_fixed.tar.gz && rm SKU110K_fixed.tar.gz
```

### After sync (on FITLAB)

```bash
cd "$SHARED/datasets/COCO" && mkdir -p official/annotations \
  && unzip -j -o annotations_trainval2017.zip annotations/instances_train2017.json -d official/annotations
source env/fitlab.env && python -c "
from la.data.official import load_official
for n in ['SROIE','HierText','DocLayNet','COCO']:
    try: print(n, len(load_official(n)))
    except Exception as e: print(n, 'MISSING:', e)"
```
