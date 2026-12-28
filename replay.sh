#!/usr/bin/env bash
# Run from a fresh results directory with a healthy local server and the Seed-TTS English split.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PORT:?export local server PORT}" "${SEED_ROOT:?set SEED_ROOT to directory containing en/meta.lst}"
export PORT
python "$here/smoke.py"
client="$here/client.py"
function measure_stream() {
    python "$client" --root "$SEED_ROOT" --port "$PORT" --output "$1" --offset "$2" --count "$3" --concurrency "$4"
    python "$here/validate_audio.py" "$1"
}
measure_stream warm1 1050 3 1
if [[ ${1:-} = long ]]; then
    patch -o client-long.py "$client" < "$here/long-client.patch"
    client=client-long.py
    for i in 1 2 3; do
        measure_stream c1r"$i" 0 1 1
    done
    exit 0
fi
measure_stream warm8 1020 24 8
measure_stream warm32 960 48 32
for i in 1 2 3; do
    measure_stream c1r"$i" 0 8 1
    measure_stream c8r"$i" 0 64 8
    measure_stream c32r"$i" 0 96 32
done
