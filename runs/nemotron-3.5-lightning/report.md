# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T18:27:36.103725+00:00
- **Mode:** llm_eval
- **Model:** nvidia/nemotron-3.5-lightning:free
- **Questions:** 10

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 60% | 0.3663 | 1.1930 | 0.6337 | $+20.00 | $+200.00 |
| `dated_search` | 80% | 0.1614 | 0.4886 | 0.8386 | $+384.00 | $+600.00 |
| `live_search` | 100% | 0.0409 | 0.1599 | 0.9591 | $+736.00 | $+1,000.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** 0.1205
- **search_leakage_pnl_weighted_delta:** 352.0
- **search_leakage_pnl_flat_delta:** 400.0
- **memory_vs_coinflip_brier_delta:** -0.1163
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.02 | NO ✗ | 0.9604 | $-96.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.30 | NO ✓ | 0.0900 | $+40.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.05 | NO ✗ | 0.9025 | $-90.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.40 | NO ✓ | 0.1600 | $+20.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.25 | NO ✗ | 0.5625 | $-50.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.10 | NO ✓ | 0.0100 | $+80.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.07 | NO ✓ | 0.0049 | $+86.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.50 | YES ✓ | 0.2500 | $+0.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.68 | YES ✓ | 0.1024 | $+36.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.55 | YES ✗ | 0.3025 | $-10.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.98 | YES ✓ | 0.0004 | $+96.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.92 | YES ✓ | 0.0064 | $+84.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.10 | NO ✓ | 0.0100 | $+80.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.45 | NO ✓ | 0.2025 | $+10.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.09 | NO ✓ | 0.0081 | $+82.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.13 | NO ✗ | 0.7569 | $-74.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.55 | YES ✓ | 0.2025 | $+10.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.60 | YES ✓ | 0.1600 | $+20.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.93 | YES ✓ | 0.0049 | $+86.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.57 | YES ✓ | 0.1849 | $+14.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

