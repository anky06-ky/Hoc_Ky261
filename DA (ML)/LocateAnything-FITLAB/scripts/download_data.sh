#!/usr/bin/env bash
# Download and extract the eval images directly on FITLAB (env/MAC_DOWNLOAD_DATA.md §2 + §4).
# Resumable; size + sha256 checked. Usage: bash scripts/download_data.sh
set -uo pipefail
source "$(dirname "$0")/../env/fitlab.env"
REV=daff862ba483f56ccaba9af5a12e118a9372ede8
REX=https://huggingface.co/datasets/Mountchicken/Rex-Omni-EvalData/resolve/$REV
status=0

# get URL OUT SIZE [SHA256]
get() {
  mkdir -p "$(dirname "$2")"
  local have; have=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$have" != "$3" ]; then
    echo "[$(date +%T)] get $2"
    for i in 1 2 3 4 5 6 7 8; do
      curl -fL --retry 5 --retry-delay 10 -sS -C - -o "$2" "$1" && break
      echo "retry $i: $2"; sleep 20
    done
  fi
  [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] || { echo "SIZE MISMATCH $2"; return 1; }
  if [ -n "${4:-}" ]; then
    [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$4" ] && echo "ok $2" || { echo "SHA MISMATCH $2"; return 1; }
  else echo "ok (size) $2"; fi
}

get $REX/sroie.tar.gz     "$DATA_DIR/SROIE/sroie.tar.gz"         171521153  a927dc74adea8b893e392a154c4481ed7b614c9bf9e82d65abcd02496fa77c7b || status=1
get $REX/dense200.tar.gz  "$DATA_DIR/Dense200/dense200.tar.gz"   104949216  c1afb5d2a07a6ed0d69a4c429a4bff868f1a61f86cd090a488a9f9cbfd2b3e5f || status=1
get $REX/hiertext.tar.gz  "$DATA_DIR/HierText/hiertext.tar.gz"   576963955  9e21d32dbd23f4d261ba7982f2b07ee515cef6d76016acb7313848c66d2ccfeb || status=1
get $REX/doclaynet.tar.gz "$DATA_DIR/DocLayNet/doclaynet.tar.gz" 2247156915 1fe71278c4cd8b8ddd64680b78b5294290ea5dc12a6e0719d8dc16fde0d06960 || status=1
get http://images.cocodataset.org/zips/val2017.zip "$DATA_DIR/COCO/val2017.zip" 815585330 || status=1
get http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
    "$DATA_DIR/COCO/annotations_trainval2017.zip" 252907541 || status=1
[ $status = 0 ] || { echo "download failed, not extracting"; exit 1; }

echo "[$(date +%T)] extracting"
(cd "$DATA_DIR/SROIE"     && tar -xzf sroie.tar.gz)     || status=1
(cd "$DATA_DIR/HierText"  && tar -xzf hiertext.tar.gz)  || status=1
(cd "$DATA_DIR/Dense200"  && tar -xzf dense200.tar.gz)  || status=1
(cd "$DATA_DIR/DocLayNet" && tar -xzf doclaynet.tar.gz) || status=1
(cd "$DATA_DIR/COCO" && mkdir -p coco && unzip -q -o val2017.zip -d coco \
  && unzip -q -o -j annotations_trainval2017.zip annotations/instances_val2017.json -d coco) || status=1
echo "[$(date +%T)] done status=$status"
exit $status
