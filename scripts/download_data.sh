#!/usr/bin/env bash
# Fetch BCI Competition IV 2a in the BNCI-Horizon .mat format (both sessions, with labels).
# Primary source: the BNCI Horizon 2020 database (same files MOABB's BNCI2014_001 uses).
# Fallback: the Kaggle mirror reader443/bci-competition-iv-dataset-2a-in-mat-format
#           (byte-identical files; needs `pip install kaggle` and an API token).
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST"
ok=1
for s in 1 2 3 4 5 6 7 8 9; do
  for sess in T E; do
    f="A0${s}${sess}.mat"
    [ -s "$DEST/$f" ] && continue
    echo "downloading $f"
    if ! curl -fsSL --retry 3 -o "$DEST/$f" "https://bnci-horizon-2020.eu/database/data-sets/001-2014/$f"; then
      rm -f "$DEST/$f"; ok=0; break 2
    fi
  done
done
if [ "$ok" = 0 ]; then
  echo "BNCI server unreachable - trying the Kaggle mirror"
  kaggle datasets download -d reader443/bci-competition-iv-dataset-2a-in-mat-format -p "$DEST/.." --unzip
  find "$DEST/.." -name 'A0*.mat' -not -path "$DEST/*" -exec mv {} "$DEST/" \;
fi
ls -la "$DEST"
