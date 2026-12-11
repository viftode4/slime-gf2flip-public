#!/usr/bin/env bash
set -euo pipefail

url=https://ml.informatik.uni-freiburg.de/research-artifacts/jahs_bench_201/v1.0.0/metric_data.tar
range=10921259520-15642761581
etag='"62ab8d03-630120800"'
member_bytes=4721502062
test "$(df -B1 --output=avail . | tail -1)" -ge "$((member_bytes + 2000000000))"
status=$(curl --fail --silent --show-error --max-time 1800 --max-filesize "$member_bytes" \
    --range "$range" --header "If-Match: $etag" --dump-header member.headers \
    --output raw.pkl.gz --write-out '%{http_code}' "$url")
test "$status" = 206
tr -d '\r' < member.headers | grep -Fxi "content-range: bytes $range/26576291840"
tr -d '\r' < member.headers | grep -Fxi "etag: $etag"
test "$(wc -c < raw.pkl.gz)" -eq "$member_bytes"
sha256sum raw.pkl.gz

gunzip -c raw.pkl.gz > raw.pkl; ls -l raw.pkl; rm raw.pkl.gz; df -B1 --output=avail . | tail -1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/time -f 'decode_peak_rss_kib=%M decode_elapsed_seconds=%e decode_exit=%x' \
    python3 -B jahs_ingest_v2.py raw.pkl jahs-cell-exclusion.json
