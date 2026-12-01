# Results

All numbers: decoder trained on session T (day 1) only, evaluated on session E (day 2).

## Offline 4-class benchmark (window cue+0.5–2.5 s)

| Subject | CSP + LDA | Riemannian MDM | Riemannian Tangent Space + LR | EEGNet-8,2 |
|---|---|---|---|---|
| A01 | 76.4% (κ 0.69) | 74.7% (κ 0.66) | 81.6% (κ 0.75) | 74.3% (κ 0.66) |
| A02 | 43.4% (κ 0.25) | 41.7% (κ 0.22) | 45.5% (κ 0.27) | 43.4% (κ 0.25) |
| A03 | 78.1% (κ 0.71) | 72.9% (κ 0.64) | 83.7% (κ 0.78) | 85.4% (κ 0.81) |
| A04 | 63.5% (κ 0.51) | 56.9% (κ 0.43) | 60.8% (κ 0.48) | 52.8% (κ 0.37) |
| A05 | 43.4% (κ 0.25) | 41.0% (κ 0.21) | 41.7% (κ 0.22) | 51.4% (κ 0.35) |
| A06 | 46.2% (κ 0.28) | 40.3% (κ 0.20) | 47.9% (κ 0.31) | 43.4% (κ 0.25) |
| A07 | 65.6% (κ 0.54) | 49.7% (κ 0.33) | 78.8% (κ 0.72) | 73.6% (κ 0.65) |
| A08 | 72.9% (κ 0.64) | 69.1% (κ 0.59) | 78.8% (κ 0.72) | 77.1% (κ 0.69) |
| A09 | 74.0% (κ 0.65) | 65.3% (κ 0.54) | 69.1% (κ 0.59) | 78.5% (κ 0.71) |
| **mean ± sd** | **62.6%** ± 13.7% (κ 0.50) | **56.8%** ± 13.4% (κ 0.42) | **65.3%** ± 15.8% (κ 0.54) | **64.4%** ± 15.5% (κ 0.53) |
| inference / window | 0.77 ms | 1.23 ms | 1.19 ms | 0.55 ms |

Reference point: the BCI Competition IV 2a winner (FBCSP) scored mean κ = 0.57 on the same split.

## Online models: 4 MI classes + rest (idle state)

| Pipeline | 4-class acc | 5-class balanced acc | rest-vs-intent AUC |
|---|---|---|---|
| CSP + LDA | 60.0% | 52.4% | 0.798 |
| Riemannian MDM | 56.8% | 50.0% | 0.756 |
| Riemannian Tangent Space + LR | 64.8% | 57.8% | 0.845 |
| EEGNet-8,2 | 62.7% | 61.9% | 0.925 |

## Pseudo-online center-out task — Riemannian Tangent Space + LR + rest

Continuous session-E replay through the online code path (10-sample chunks, decode every 40 ms). Control dynamics tau=0.5 s, gamma=3.0, speed=400 px/s (chosen on session T by leave-one-run-out). Targets 250 px from centre, radius 60 px, 4 s per trial.

| Subject | hit | wrong target | timeout | time to hit | bits/min |
|---|---|---|---|---|---|
| A01 | 56.2% | 29.2% | 14.6% | 2.28 s | 8.30 |
| A02 | 28.8% | 50.0% | 21.2% | 1.71 s | 0.16 |
| A03 | 55.6% | 30.9% | 13.5% | 2.23 s | 8.24 |
| A04 | 39.9% | 30.6% | 29.5% | 2.49 s | 1.62 |
| A05 | 24.0% | 34.7% | 41.3% | 2.28 s | 0.00 |
| A06 | 27.8% | 55.2% | 17.0% | 1.58 s | 0.10 |
| A07 | 60.1% | 13.9% | 26.0% | 2.84 s | 7.62 |
| A08 | 36.1% | 44.8% | 19.1% | 1.89 s | 1.39 |
| A09 | 37.8% | 33.0% | 29.2% | 2.48 s | 1.31 |
| **mean** | **40.7%** | 35.8% | 23.5% | 2.20 s | **3.19** |

## Pseudo-online center-out task — EEGNet-8,2 + rest

Continuous session-E replay through the online code path (10-sample chunks, decode every 40 ms). Control dynamics tau=0.5 s, gamma=3.0, speed=400 px/s (chosen on session T by leave-one-run-out). Targets 250 px from centre, radius 60 px, 4 s per trial.

| Subject | hit | wrong target | timeout | time to hit | bits/min |
|---|---|---|---|---|---|
| A01 | 33.3% | 51.4% | 15.3% | 1.64 s | 0.86 |
| A02 | 19.8% | 46.5% | 33.7% | 1.87 s | 0.00 |
| A03 | 29.5% | 48.6% | 21.9% | 1.44 s | 0.24 |
| A04 | 18.4% | 50.7% | 30.9% | 1.55 s | 0.00 |
| A05 | 25.0% | 53.5% | 21.5% | 1.40 s | 0.00 |
| A06 | 23.3% | 53.8% | 22.9% | 1.77 s | 0.00 |
| A07 | 56.6% | 25.7% | 17.7% | 2.55 s | 7.26 |
| A08 | 23.3% | 50.7% | 26.0% | 1.55 s | 0.00 |
| A09 | 28.1% | 47.6% | 24.3% | 1.67 s | 0.11 |
| **mean** | **28.6%** | 47.6% | 23.8% | 1.72 s | **0.94** |

## Real-time latency (live 3-process LSL pipeline)

| Decoder | updates | median | p95 | p99 | max | EEG→decoder | decode | decoder→UI | render+flip |
|---|---|---|---|---|---|---|---|---|---|
| Riemannian Tangent Space + LR | 7484 | **7.2 ms** | 10.6 ms | 16.4 ms | 52.6 ms | 0.33 | 1.88 | 0.28 | 4.48 |
| EEGNet-8,2 | 7471 | **8.0 ms** | 11.1 ms | 16.1 ms | 95.5 ms | 0.41 | 1.80 | 0.30 | 5.18 |

Every decoder update of the run is included. 'decode' = filter + covariance/CNN + smoothing; 'render+flip' = event-driven frame draw after a control sample arrives.
