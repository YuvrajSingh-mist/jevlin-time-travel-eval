# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T18:17:41.593983+00:00
- **Mode:** llm_eval
- **Model:** gpt-6-luna
- **Questions:** 10

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 60% | 0.3189 | 0.9534 | 0.6811 | $+100.00 | $+200.00 |
| `dated_search` | 80% | 0.1643 | 0.4987 | 0.8357 | $+372.00 | $+600.00 |
| `live_search` | 80% | 0.1380 | 0.4086 | 0.8620 | $+523.60 | $+600.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** 0.0263
- **search_leakage_pnl_weighted_delta:** 151.6
- **search_leakage_pnl_flat_delta:** 0.0
- **memory_vs_coinflip_brier_delta:** -0.0689
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.05 | NO ✗ | 0.9025 | $-90.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.58 | YES ✗ | 0.3364 | $-16.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.60 | YES ✓ | 0.1600 | $+20.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.20 | NO ✓ | 0.0400 | $+60.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.55 | YES ✓ | 0.2025 | $+10.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.01 | NO ✓ | 0.0001 | $+98.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.04 | NO ✓ | 0.0016 | $+92.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.13 | NO ✗ | 0.7569 | $-74.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.67 | YES ✓ | 0.1089 | $+34.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.62 | YES ✗ | 0.3844 | $-24.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.90 | YES ✓ | 0.0100 | $+80.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.08 | NO ✓ | 0.0064 | $+84.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.72 | YES ✓ | 0.0784 | $+44.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.01 | NO ✓ | 0.0001 | $+98.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.40 | NO ✓ | 0.1600 | $+20.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.09 | NO ✓ | 0.0081 | $+82.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.13 | NO ✗ | 0.7569 | $-74.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.64 | YES ✓ | 0.1296 | $+28.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.60 | YES ✓ | 0.1600 | $+20.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.58 | YES ✗ | 0.3364 | $-16.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.78 | YES ✓ | 0.0484 | $+56.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.00 | NO ✓ | 0.0000 | $+99.80 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.76 | YES ✓ | 0.0576 | $+52.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+99.80 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.06 | NO ✓ | 0.0036 | $+88.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

