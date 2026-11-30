#!/usr/bin/env bash
# Download the official train splits for P4 training directly on FITLAB (Phong, 2026-10-18:
# no Mac step). Layout matches src/la/data/official.py ($DATA_DIR/<name>/official/...).
# Resumable; size checked, sha256 checked where the source publishes it.
#   bash scripts/download_train_data.sh            # SROIE, HierText, DocLayNet (8 shards), COCO
#   DOCLAYNET_SHARDS=29 bash scripts/download_train_data.sh   # more DocLayNet shards
set -uo pipefail
source "$(dirname "$0")/../env/fitlab.env"
status=0

# get URL OUT SIZE [SHA256]  (same as scripts/download_data.sh, more retries: the link drops)
get() {
  mkdir -p "$(dirname "$2")"
  local have; have=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$have" != "$3" ]; then
    echo "[$(date +%T)] get $2"
    for i in $(seq 1 30); do
      curl -fL --retry 5 --retry-delay 10 -sS -C - -o "$2" "$1" && break
      echo "retry $i: $2"; sleep 30
    done
  fi
  [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] || { echo "SIZE MISMATCH $2"; return 1; }
  if [ -n "${4:-}" ]; then
    [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$4" ] && echo "ok $2" || { echo "SHA MISMATCH $2"; return 1; }
  else echo "ok (size) $2"; fi
}

# SROIE: 626 trainval receipts (HF jsdnrs/ICDAR2019-SROIE, pinned revision)
SROIE_REV=bffe40c26759f3376ec2b3ae9031dbba54cd587c
get https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/$SROIE_REV/data/train-00000-of-00001.parquet \
    "$DATA_DIR/SROIE/official/data/train-00000-of-00001.parquet" 318620215 \
    b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887 || status=1

# HierText train: GT from the archived GitHub repo, images from the public Open Images bucket
get https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/train.jsonl.gz \
    "$DATA_DIR/HierText/official/gt/train.jsonl.gz" 59214216 || status=1
get https://open-images-dataset.s3.amazonaws.com/ocr/train.tgz \
    "$DATA_DIR/HierText/official/train.tgz" 2798458845 || status=1

# DocLayNet train: first $DOCLAYNET_SHARDS of 29 parquet shards (HF docling-project/DocLayNet-v1.1)
DLN_REV=5e89392376049f4d589ea339ed64468310ed5c3f
DLN=https://huggingface.co/datasets/docling-project/DocLayNet-v1.1/resolve/$DLN_REV/data
n=0
while read -r name size sha; do
  [ "$n" -lt "${DOCLAYNET_SHARDS:-8}" ] || break
  get "$DLN/$name" "$DATA_DIR/DocLayNet/official/data/$name" "$size" "$sha" || status=1
  n=$((n + 1))
done <<'EOF'
train-00000-of-00029-8b4e0831de777e83.parquet 1129099675 f0e668f5aa5b0ecda49236413a6da1e9172846ec0178584533eb349ec6d0fdce
train-00001-of-00029-d8ed8f026d2b915d.parquet 1116465402 ae94983dc59a6e1547165f82bb56e1d094cdc3c35c77174874ffee64ec0d5111
train-00002-of-00029-9871133122d7f4d6.parquet 1148552898 de2156030dca68a0be577859c5868b0cc93cd72a6107776746635384c97940d8
train-00003-of-00029-dde74dfbce4ea8b7.parquet 1116650778 d6a4aa1c52dda94fa41dbe49e3ac20ff63713e4093d82db9c1c028dc1ff9698c
train-00004-of-00029-af2bbf54a5a016c8.parquet 1062923730 033b986a1f738e9b61bea95e30d66ad9e40c2978b6a28a0ecb7f9b70a6c47f01
train-00005-of-00029-cbdcc6ff0b55a7dc.parquet 1055952846 04a2b39ec9b7570d1622f446f7009a52e8897e144bbec557a1e7fb57c0e887be
train-00006-of-00029-7f1b7d8e4c18fbd7.parquet 1058348068 919bcbc1a5311292fd875fc4ecde6c12b5cc5bd9d83aaf1f66279f3847f3367c
train-00007-of-00029-b66a5e122a1c9d95.parquet 1074562993 12f2ad961565eb62371a65cf529c9b4009c35b85d8d5737839e2198857aba508
EOF

# COCO train2017 images (annotations come from the zip scripts/download_data.sh already fetched)
get http://images.cocodataset.org/zips/train2017.zip "$DATA_DIR/COCO/official/train2017.zip" 19336861798 || status=1

[ $status = 0 ] || { echo "[$(date +%T)] download failed, not extracting"; exit 1; }

echo "[$(date +%T)] extracting"
(cd "$DATA_DIR/HierText/official" && { [ -d train ] || tar -xzf train.tgz; }) || status=1
(cd "$DATA_DIR/COCO/official" && { [ -d train2017 ] || unzip -q train2017.zip; } \
  && unzip -q -o -j ../annotations_trainval2017.zip annotations/instances_train2017.json -d annotations) || status=1
echo "[$(date +%T)] checking loaders"
python - <<'EOF' || status=1
from la.data.official import load_official
for n in ["SROIE", "HierText", "DocLayNet", "COCO"]:
    print(n, len(load_official(n)))
EOF
echo "[$(date +%T)] done status=$status"
exit $status
