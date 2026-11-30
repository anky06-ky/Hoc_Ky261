#!/usr/bin/env bash
# Download the RefCOCOg (umd) eval annotations of Rex-Omni-EvalData (same pinned revision as
# scripts/download_data.sh). Annotations only: the images are COCO train2014 ids, read from
# datasets/COCO/official/train2017 (COCO 2017 keeps the 2014 ids). Resumable; size + git blob
# sha1 (the HF tree oid of these non-LFS files) checked, then sha256 printed for the registry.
# Usage: bash scripts/download_refcocog.sh
set -uo pipefail
source "$(dirname "$0")/../env/fitlab.env"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE      # this script is the one place that goes online
REV=daff862ba483f56ccaba9af5a12e118a9372ede8
REX=https://huggingface.co/datasets/Mountchicken/Rex-Omni-EvalData/resolve/$REV
OUT=$DATA_DIR/RefCOCOg/_annotations/box_eval
status=0

git_blob_sha1() {  # sha1 of "blob <size>\0<content>", the git object id
  python3 -I -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$1"
}

# get URL OUT SIZE GIT_SHA1
get() {
  mkdir -p "$(dirname "$2")"
  local have; have=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$have" != "$3" ]; then
    [ "$have" -gt "$3" ] 2>/dev/null && rm -f "$2"
    echo "[$(date +%T)] get $2"
    for i in 1 2 3 4 5 6 7 8; do
      curl -fL --retry 5 --retry-delay 10 -sS -C - -o "$2" "$1" && break
      echo "retry $i: $2"; sleep 20
    done
  fi
  [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] || { echo "SIZE MISMATCH $2"; return 1; }
  [ "$(git_blob_sha1 "$2")" = "$4" ] || { echo "SHA1 MISMATCH $2"; return 1; }
  echo "ok $2 sha256=$(sha256sum "$2" | cut -d' ' -f1)"
}

get $REX/_annotations/box_eval/RefCOCOg_val.jsonl  "$OUT/RefCOCOg_val.jsonl"  1433704 ebe72f932c6fe4979e23cb2ce5a42bf3ac8935aa || status=1
get $REX/_annotations/box_eval/RefCOCOg_test.jsonl "$OUT/RefCOCOg_test.jsonl" 2816113 d20bc602f531767e1706f199d856f810b418ab87 || status=1
echo "[$(date +%T)] done status=$status"
exit $status
