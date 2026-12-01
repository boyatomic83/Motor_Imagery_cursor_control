#!/usr/bin/env bash
# Live end-to-end latency: real-time LSL replay -> decoder node -> headless cursor UI.
# Logs every decoder update's latency breakdown to results/latency_<pipeline>.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
DUR="${DUR:-300}"
for p in ts_lr eegnet; do
  python -m micursor.demo --subject 3 --pipeline "$p" --headless --duration "$DUR" --log "results/latency_$p.csv"
done
