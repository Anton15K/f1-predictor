# F1 Podium Predictor — Design Spec

**Date:** 2026-04-18
**Status:** Approved (pending final user review of this document)
**Target implementation:** v1

## 1. Goal

Build a system that predicts, for any Formula 1 race, the probability that each driver finishes on the podium (top 3). The system produces two kinds of predictions:

- **Pre-race:** a forecast made before the lights go out, using grid/qualifying data and historical form.
- **In-race:** a live forecast that updates each lap as the race progresses, using live timing from the f1-dash realtime service plus all the pre-race features.

Predictions are consumed through a small standalone web dashboard that can be fed either by a live f1-dash session or by a replay of a historical race from the archive.

## 2. Scope

### 2.1 In scope for v1

1. Data exploration notebook over `F1 World Championship Archive/` CSVs.
2. Static visualization plots (matplotlib/seaborn) saved to `artifacts/figures/`.
3. DuckDB-backed data layer with typed query helpers.
4. Feature engineering modules for pre-race and in-race feature sets (shared between training and inference).
5. Two trained LightGBM models — `prerace.lgb` and `inrace.lgb` — plus probability calibrators.
6. Evaluation report with Brier score, top-3 accuracy, calibration curves, and baselines.
7. Live dashboard (FastAPI + small HTML/JS page) subscribing to f1-dash realtime over websocket.
8. Replay mode: replay a past race lap-by-lap from the CSV archive so the dashboard can be validated without a live race.

### 2.2 Explicitly NOT in v1

- Deep learning or sequence models (LSTM/Transformer over raw lap sequences).
- Plackett-Luce or any jointly-ranked podium model. **Kept in mind as a v2 path** — the code is structured so this can be added as a sibling model without rewiring anything.
- Weather integration.
- Bet sizing / portfolio logic.
- Authentication, multi-user, deployment beyond localhost.
- Mobile / polished UI.
- Real-time model retraining or online learning.
- Alerting, metrics pipeline (structured stdout logs only).

## 3. Modeling approach

**Approach 1: per-driver binary classifier.** One LightGBM model predicts P(driver finishes top-3) for each `(race, driver)` row independently. After inference, probabilities are optionally renormalized per race so they sum to 3.0.

Chosen over Plackett-Luce (Approach 2) and regression + Monte Carlo (Approach 3) for simplicity, fast iteration, and well-calibrated probabilities out of the box. Approach 2 is a known future path if calibration or coherence becomes a problem.

## 4. Architecture

```
f1-predictor/
├── F1 World Championship Archive/   # existing CSVs (read-only source of truth)
├── f1-dash/                          # existing Rust project, runs via docker-compose
├── src/f1pred/
│   ├── data/
│   │   ├── schema.py      # pinned CSV column schemas
│   │   ├── ingest.py      # CSV → DuckDB (idempotent rebuild)
│   │   └── db.py          # get_conn(), typed query helpers
│   ├── features/
│   │   ├── pre_race.py    # pure functions, DuckDB → DataFrame
│   │   └── in_race.py     # pure functions, DuckDB + live snapshot → DataFrame
│   ├── models/
│   │   ├── train.py       # trains both models, writes artifacts
│   │   ├── predict.py     # predict_podium_prerace / predict_podium_inrace
│   │   └── calibration.py # isotonic/sigmoid probability calibration
│   ├── eval/
│   │   ├── metrics.py     # Brier, top-3 accuracy, log loss
│   │   ├── splits.py      # time-based train/val/test splits
│   │   └── baselines.py   # grid-position and quali-top-3 baselines
│   ├── viz/               # plotting functions called from notebooks
│   ├── live/
│   │   ├── client.py      # f1-dash websocket client
│   │   └── state_tracker.py # in-memory race state (positions, gaps, stints)
│   ├── replay/
│   │   └── source.py      # replays a historical race as lap events
│   └── serve/
│       ├── app.py         # FastAPI app
│       ├── ws.py          # websocket push to frontend
│       └── static/        # HTML + JS dashboard
├── notebooks/
│   ├── 01_explore.ipynb
│   ├── 02_features_sanity.ipynb
│   └── 03_eval.ipynb
├── artifacts/             # gitignored
│   ├── f1.duckdb
│   ├── figures/           # saved PNGs
│   ├── models/            # .lgb + calibrator.pkl + feature_cols.json
│   └── reports/eval.md
├── tests/
├── docs/superpowers/specs/
└── pyproject.toml         # uv-managed, Python 3.12
```

### 4.1 Module boundaries

- `features/` modules are pure: DuckDB connection + inputs in, DataFrame out. Shared by training and inference — zero duplication.
- `live/` and `replay/` emit the same event shape (`{lap: N, cars: [...]}`). `serve/` does not know which source is upstream.
- `models/predict.py` exposes `predict_podium_prerace(rows) -> {driverId: prob}` and `predict_podium_inrace(state) -> {driverId: prob}`. The dashboard only calls these.
- Approach 2 (Plackett-Luce) would be added as `models/plackett.py` in the future without changing the public interface.

## 5. Data strategy

### 5.1 Training window

Use **2014 → present** (the turbo-hybrid era). ~12 seasons × ~22 races ≈ 260 races ≈ 5K race-driver rows. Pre-2014 data is excluded because rule changes (2014, 2022) shift pace, tire, and pit-strategy distributions enough that older data adds noise rather than signal for a 2026 predictor. If the model proves data-hungry, earlier seasons can be added with an `era` feature.

### 5.2 Time-based split

- Train: 2014–2023
- Validation: 2024
- Test: 2025

No shuffling. Random splits leak future into past and invalidate evaluation.

### 5.3 Labels

- Each training row = one `(raceId, driverId)` pair.
- Label `= 1 if positionOrder ≤ 3 else 0`.
- Rows where `statusId` is "DNS" (did not start) are dropped from both training and inference.
- DNF rows stay in training with label `0`.

### 5.4 Features

All features are computed with strict time-ordering guardrails (see §5.5).

**Pre-race features:**

- `grid` (starting position)
- `quali_gap_to_pole_ms`
- `q3_participation` (0/1)
- `driver_last5_avg_finish`
- `driver_last5_podium_rate`
- `driver_last5_dnf_rate`
- `driver_season_points`
- `constructor_last5_avg_finish`
- `constructor_season_points`
- `driver_circuit_last3_avg_finish`
- `driver_circuit_last3_podium_rate`
- `constructor_circuit_last3_avg_finish`
- `circuitId` (categorical)
- `round` (in season)
- `year`

**In-race features** (snapshot at lap `L`, predicting final podium):

- All pre-race features above (unchanged).
- `current_position`
- `gap_to_leader_ms`
- `gap_to_ahead_ms`, `gap_to_behind_ms`
- `laps_completed_frac` (= `L / total_laps`)
- `pit_stops_so_far`
- `stint_age_laps` (laps since last pit)
- `pace_last5_avg_ms` (rolling mean of last 5 lap times)
- `pace_delta_vs_median_ms` (this driver vs race median over last 5 laps)
- `safety_car_flag` (0/1; derived from anomalous lap-time distribution + status codes)
- `position_delta_from_grid` (= `current_position - grid`)

### 5.5 Leakage guardrails

- **In-race training rows at lap `L` only use data from laps `≤ L`**. CI-enforced test.
- **Rolling form features (`last5_*`) only use races with `date < current_race.date`**. Sorted by date, not by `raceId`.
- Feature-building code takes an explicit `as_of` argument; there is no "all rows" shortcut.

### 5.6 Storage — DuckDB

Single embedded DB file: `artifacts/f1.duckdb`.

**Why DuckDB**: columnar + vectorized makes analytical queries (rolling windows, per-circuit aggregates) an order of magnitude faster than SQLite; zero-server so no ops overhead; reads CSVs natively so CSVs remain the source of truth; fast enough on single-row lookups for live inference.

**Schema**: one table per CSV, with typed columns and indexes on high-use join keys.

- `races(raceId PK, year, round, circuitId, date, ...)`
- `results(resultId PK, raceId, driverId, constructorId, grid, positionOrder, statusId, ...)` — indexes on `(raceId)`, `(driverId)`, `(constructorId)`
- `lap_times(raceId, driverId, lap, position, milliseconds)` — compound indexes on `(raceId, driverId, lap)` and `(raceId, lap)`
- `qualifying`, `pit_stops`, `drivers`, `constructors`, `circuits`, `driver_standings`, `constructor_standings`, `status`, `sprint_results`, `seasons` — loaded as-is.

**Materialized feature tables** (built at training time):
- `features_prerace(raceId, driverId, <feature_cols>, label)`
- `features_inrace(raceId, driverId, lap, <feature_cols>, label)` — snapshots at every 5th lap of each race. At ~260 races × ~60 laps × ~20 drivers ≈ 310K rows per-lap, sampling every 5th lap gives ~60K training rows — tractable without losing signal.

**Ingest pipeline**: `python -m f1pred.data.ingest` wipes and rebuilds the DB from the CSVs. Idempotent. Runs in ~5 seconds. The `.duckdb` file is gitignored — the CSVs are the source of truth and the DB is derived.

**Live session state** (current lap, positions, gaps while a race is running) stays **in-memory** in `live/state_tracker.py`. It is ephemeral, high-churn, and does not belong in DuckDB. DuckDB serves historical features only.

**Access layer**: `data/db.py` exposes `get_conn()` and typed query functions like `get_driver_history(driverId, before_date, n=5)` and `get_circuit_history(circuitId, driverId, n=3)`. No raw SQL outside this module.

## 6. Data flow

### 6.1 Training (offline, one command)

```
CSVs ─► data.ingest ─► DuckDB
                         │
                         ├─► features.build_prerace(conn) ─► features_prerace table
                         └─► features.build_inrace(conn)  ─► features_inrace table
                                      │
                                      ▼
                    time-split → LightGBM.fit() → isotonic calibration
                                      │
                                      ▼
                   artifacts/models/{prerace,inrace}.lgb + calibrator.pkl + feature_cols.json
                                      │
                                      ▼
                        eval → artifacts/reports/eval.md + figures/
```

Command: `python -m f1pred.models.train`.

### 6.2 Pre-race inference

1. User selects a race in the UI.
2. Backend loads qualifying + driver/constructor history for that race from DuckDB (or from f1-dash `api` for future races).
3. `features.build_prerace_for_race(conn, raceId)` returns one row per driver.
4. `predict_podium_prerace(rows)` returns `{driverId: prob}`.
5. Probabilities are renormalized so they sum to 3.0 per race.
6. Result is pushed to the frontend, rendered as a sorted bar chart.

### 6.3 In-race inference (live)

```
f1-dash realtime ws  ──►  live.client  ──►  live.state_tracker
(or replay.source)                          (holds current race snapshot:
                                             positions, gaps, stints, laps)
                                                       │
                                   on each lap update  │
                                                       ▼
                                   features.build_inrace_snapshot()
                                                       │
                                                       ▼
                                        models.predict_podium_inrace()
                                                       │
                                                       ▼
                                 serve.ws push ──► frontend updates bars
```

In-race probabilities are renormalized per race snapshot to sum to 3.0 before being pushed to the frontend, matching the pre-race convention.

### 6.4 Replay mode

Same pipeline; `live.client` is swapped for `replay.source`, which iterates `lap_times` + `pit_stops` from DuckDB for a chosen historical race and emits events with configurable delay (default 200 ms/lap for fast playback; optional real-time pacing).

### 6.5 Driver identity mapping

f1-dash uses its own driver identifiers (racing number or short code such as `HAM`). The historical CSV has integer `driverId` and 3-letter `code`. A mapping `live_id → driverId` is built at session start from the `code` field. Unknown codes (a new driver absent from the CSV) fall back to league-average rolling-form features; a warning is logged with the code.

### 6.6 Pre-race → in-race handoff

At the lap 1 event, the dashboard switches the primary display from pre-race probabilities to in-race probabilities. Pre-race probabilities remain visible as a secondary reference line so the delta is readable.

## 7. Error handling

### 7.1 Training-time

- **Missing qualifying**: `grid` filled with 20 (back-of-grid proxy); `quali_gap_to_pole_ms` left as NaN (LightGBM handles NaN natively — do not impute).
- **DNS rows**: dropped from training and inference.
- **Missing circuit history** (new circuit or driver's first visit): league averages.
- **Schema drift**: `data/schema.py` pins expected CSV columns; ingest hard-fails on missing required columns, warns on unknown extras.
- **Label-leakage test**: a dedicated test in the suite asserts no feature in `features_inrace` at lap `L` was computed from data with `lap > L` or `race_date >= current_race_date`. (No CI configured in v1; the test runs locally via `pytest`.)

### 7.2 Live-time

- **Websocket disconnect**: auto-reconnect with exponential backoff (1 s → 30 s cap). State tracker keeps the last snapshot; dashboard shows a "stale data" banner after 10 s without updates.
- **Unknown driver code**: synthesize a driver row with league-average rolling form; log a warning.
- **Malformed / partial event**: log, drop, continue. One bad event cannot break the session.
- **Model file missing on server start**: hard-fail with a message pointing at `python -m f1pred.models.train`.
- **Prediction exception during live inference**: catch, log, re-emit last-known probs with `stale: true`. Do not crash the loop.

### 7.3 Explicit non-goals for robustness in v1

- No retry on training failures — fix the code instead.
- No alerting, no metrics pipeline — structured logs to stdout only.
- No graceful degradation across model versions (one model version at a time).

## 8. Testing

### 8.1 Unit tests (pytest)

- `tests/test_features_prerace.py` — golden-value test on a small fixture (2 races, 4 drivers); assert exact values for rolling form and circuit history.
- `tests/test_features_inrace.py` — same with lap snapshots.
- `tests/test_leakage.py` — the leakage guardrail. Samples random `(race, lap)` pairs, asserts no feature used future data.
- `tests/test_db.py` — ingest into a temp DuckDB file, assert row counts match CSVs, assert indexes exist.
- `tests/test_predict.py` — load a trained model, predict on a fixture, assert output shape and that probs are in `[0, 1]`.
- `tests/test_state_tracker.py` — feed synthetic lap events, assert derived state (gaps, stint age) is correct.

### 8.2 Integration test

`tests/test_replay_end_to_end.py` — replays a past race through the full pipeline (`replay.source → state_tracker → features → model → FastAPI websocket`). Asserts predictions change lap-to-lap and converge toward the actual podium by the final laps. Uses a small fixture model trained on 2 seasons; completes in under 30 seconds.

## 9. Evaluation

Written to `artifacts/reports/eval.md` and `artifacts/figures/` at training time.

### 9.1 Metrics

- **Primary: Brier score** (mean squared error of predicted prob vs 0/1 outcome). Reported for pre-race and for in-race at lap-progress percentiles 0 %, 25 %, 50 %, 75 %, 90 %. In-race Brier is expected to drop monotonically as the race progresses; if it does not, the model is broken.
- **Secondary: top-3 accuracy** — are the 3 highest-prob drivers the actual podium? Reported per race, then averaged.
- **Calibration curve** — predicted vs empirical rate, 10 bins. PNG output. A well-calibrated model hugs the diagonal.
- **Log loss** as a sanity check alongside Brier.

### 9.2 Baselines to beat

- **Grid-position baseline**: empirical P(podium | grid=k) from the training set.
- **Quali-top-3 baseline**: top 3 qualifiers → 1.0, rest → 0.0.

### 9.3 Ship criteria for v1

- Pre-race Brier beats both baselines on the 2025 test set.
- In-race Brier at 50 % race distance is lower than pre-race Brier on the same test set.
- Top-3 accuracy on pre-race is ≥ 50 % (quali-top-3 baseline ≈ 45 %); higher on in-race.
- Integration test passes.
- Manual smoke: run replay mode on one 2025 race and visually confirm dashboard updates sensibly.

## 10. Tech stack

- **Python 3.12**, managed with **uv**.
- **DuckDB** as the embedded data store.
- **pandas** for feature building; **LightGBM** for modeling; **scikit-learn** for calibration and metrics.
- **matplotlib** / **seaborn** for visualizations.
- **FastAPI** + vanilla HTML/JS for the dashboard; **websockets** client for f1-dash.
- **pytest** for tests.
- f1-dash runs locally via its existing `docker-compose` setup; our service connects to its `realtime` websocket on `localhost:4000`.

## 11. Future work (noted, out of scope for v1)

- Plackett-Luce ranking model as a sibling under `models/plackett.py` for joint podium probabilities without post-hoc renormalization.
- Sequence model (LSTM/Transformer) over raw lap telemetry for in-race prediction.
- Weather integration (forecast + live conditions) as additional features.
- Online calibration during a live session.
- Packaging and deployment beyond localhost.
