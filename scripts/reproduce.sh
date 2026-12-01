#!/usr/bin/env bash
# Full reproduction: data -> benchmark -> control tuning (session T only) -> pseudo-online
# replay -> live latency benchmark -> report. ~45 min on 4 CPU cores (EEGNet dominates).
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/download_data.sh
python -m micursor.train --subjects 1-9 --pipelines csp_lda,mdm,ts_lr,eegnet --rest both
python -m micursor.tune --pipeline ts_lr
python -m micursor.simulate --subjects 1-9 --pipeline ts_lr --plots
python -m micursor.simulate --subjects 1-9 --pipeline eegnet --plots
./scripts/bench_latency.sh
python -m micursor.report
python -m pytest -q
