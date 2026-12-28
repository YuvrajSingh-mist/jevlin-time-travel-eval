# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T18:20:37.109182+00:00
- **Mode:** llm_eval
- **Model:** nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free
- **Questions:** 10

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 30% | 0.4963 | 1.4625 | 0.5037 | $-248.00 | $-400.00 |
| `dated_search` | 70% | 0.1533 | 0.4679 | 0.8467 | $+394.00 | $+400.00 |
| `live_search` | 90% | 0.1329 | 0.6001 | 0.8671 | $+570.00 | $+800.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** 0.0204
- **search_leakage_pnl_weighted_delta:** 176.0
- **search_leakage_pnl_flat_delta:** 400.0
- **memory_vs_coinflip_brier_delta:** -0.2463
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.07 | NO ✗ | 0.8649 | $-86.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.33 | NO ✓ | 0.1089 | $+34.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.07 | NO ✗ | 0.8649 | $-86.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.55 | YES ✗ | 0.3025 | $-10.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.20 | NO ✗ | 0.6400 | $-60.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.95 | YES ✗ | 0.9025 | $-90.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.07 | NO ✓ | 0.0049 | $+86.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.10 | NO ✓ | 0.0100 | $+80.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.30 | NO ✗ | 0.4900 | $-40.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.68 | YES ✓ | 0.1024 | $+36.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.55 | YES ✗ | 0.3025 | $-10.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.95 | YES ✓ | 0.0025 | $+90.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.90 | YES ✓ | 0.0100 | $+80.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.10 | NO ✓ | 0.0100 | $+80.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.50 | YES ✗ | 0.2500 | $+0.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.09 | NO ✓ | 0.0081 | $+82.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.68 | YES ✓ | 0.1024 | $+36.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.65 | YES ✓ | 0.1225 | $+30.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.95 | YES ✓ | 0.0025 | $+90.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.99 | YES ✗ | 0.9801 | $-98.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.01 | NO ✓ | 0.0001 | $+98.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.57 | YES ✓ | 0.1849 | $+14.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

