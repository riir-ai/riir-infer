#!/bin/sh
# i1394 Lane B — TriviaQA page fetcher for the B-T1 item build.
#
# The reflex fetch_datasets.sh protocol, narrowed to ONE split: the HF
# datasets-server /rows API pages of `mandarjoshi/trivia_qa`
# (config `rc.nocontext`, split `validation`) into
# `.raw/i1394/trivia_qa/validation-NNN.json`. The build lane
# (`i1394_base_accuracy --build --axis trivia`) consumes the FROZEN
# pages and stamps them BLAKE3 — this script is the only network step.
#
# 4 pages x 100 rows = 400 rows (200 items + the 200-gold distractor pool).
# PAGES=<n> overrides. SLEEP=<sec> overrides the politeness pause (the
# datasets-server 429s somewhere above ~30 req/min empirically).
set -eu

BASE="${BASE:-https://datasets-server.huggingface.co}"
DATASET="${DATASET:-mandarjoshi/trivia_qa}"
CONFIG="${CONFIG:-rc.nocontext}"
SPLIT="${SPLIT:-validation}"
PAGE=100
PAGES="${PAGES:-4}"
SLEEP="${SLEEP:-2}"
OUT="${OUT:-.raw/i1394/trivia_qa}"

mkdir -p "$OUT"

http_get() { # <url> <out>
    # -f so non-2xx exits non-zero; --retry covers transient transport.
    curl -fsSL --max-time 60 --retry 2 -o "$2" "$1"
}

rows_valid() { # <file>
    python3 -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
rows = d.get("rows")
ok = isinstance(rows, list) and len(rows) > 0 and isinstance(rows[0].get("row"), dict)
sys.exit(0 if ok else 1)
' "$1"
}

i=0
while [ "$i" -lt "$PAGES" ]; do
    num=$(printf '%03d' "$i")
    file="$OUT/validation-$num.json"
    offset=$((i * PAGE))
    if [ -f "$file" ] && rows_valid "$file"; then
        echo "skip   validation-$num.json (already fetched)"
        i=$((i + 1))
        continue
    fi
    url="$BASE/rows?dataset=$DATASET&config=$CONFIG&split=$SPLIT&offset=$offset&length=$PAGE"
    tmp="$file.tmp"
    if ! http_get "$url" "$tmp"; then
        sleep 5
        if ! http_get "$url" "$tmp"; then
            rm -f "$tmp"
            echo "FAIL   validation-$num.json (http error, offset=$offset)" >&2
            exit 1
        fi
    fi
    if ! rows_valid "$tmp"; then
        rm -f "$tmp"
        echo "FAIL   validation-$num.json (JSON error body, offset=$offset)" >&2
        exit 1
    fi
    mv "$tmp" "$file"
    echo "fetched validation-$num.json (offset=$offset)"
    sleep "$SLEEP"
    i=$((i + 1))
done

echo "done: $PAGES pages in $OUT"
