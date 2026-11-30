#!/usr/bin/env bash
# Download nvidia/LocateAnything-3B directly on FITLAB (resumable, sha256-verified).
# Skips assets/ (demo videos/images). Usage: bash scripts/download_weights.sh [dest]
set -uo pipefail
REPO=nvidia/LocateAnything-3B
DEST=${1:-/export/users/1165521/iDragonCloud/NVIDIALOCATEANYTHING/models/LocateAnything-3B}
BASE=https://huggingface.co/$REPO/resolve/main
mkdir -p "$DEST"
manifest=$(mktemp)
curl -sf --retry 5 "https://huggingface.co/api/models/$REPO/tree/main?recursive=true" \
  | python3 -c '
import json, sys
for f in json.load(sys.stdin):
    if f["type"] != "file" or f["path"].startswith("assets/"):
        continue
    sha = (f.get("lfs") or {}).get("oid", "-")
    print(f["path"], f["size"], sha)
' > "$manifest" || { echo "manifest fetch failed"; exit 2; }
echo "$(wc -l < "$manifest") files to fetch into $DEST"
status=0
while read -r path size sha; do
  out="$DEST/$path"; mkdir -p "$(dirname "$out")"
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then
    echo "[$(date +%T)] get $path ($size bytes, have $have)"
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
      curl -fL --retry 5 --retry-delay 10 -C - -o "$out" "$BASE/$path" && break
      echo "  retry $attempt for $path"; sleep 30
    done
  fi
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then echo "SIZE MISMATCH $path: $have != $size"; status=1; continue; fi
  if [ "$sha" != "-" ]; then
    got=$(sha256sum "$out" | cut -d' ' -f1)
    [ "$got" = "$sha" ] && echo "ok sha256 $path" || { echo "SHA MISMATCH $path"; status=1; }
  fi
done < "$manifest"
echo "done status=$status"
exit $status
