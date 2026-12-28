# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T18:19:06.847250+00:00
- **Mode:** llm_eval
- **Model:** gpt-6-luna
- **Questions:** 10

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 60% | 0.2686 | 0.7579 | 0.7314 | $+154.00 | $+200.00 |
| `dated_search` | 80% | 0.1632 | 0.4984 | 0.8368 | $+380.00 | $+600.00 |
| `live_search` | 90% | 0.1241 | 0.3848 | 0.8759 | $+554.80 | $+800.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** 0.0391
- **search_leakage_pnl_weighted_delta:** 174.8
- **search_leakage_pnl_flat_delta:** 200.0
- **memory_vs_coinflip_brier_delta:** -0.0186
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.57 | YES ✓ | 0.1849 | $+14.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.35 | NO ✓ | 0.1225 | $+30.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.38 | NO ✗ | 0.3844 | $-24.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.28 | NO ✓ | 0.0784 | $+44.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.40 | NO ✗ | 0.3600 | $-20.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.01 | NO ✓ | 0.0001 | $+98.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.04 | NO ✓ | 0.0016 | $+92.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.13 | NO ✗ | 0.7569 | $-74.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.67 | YES ✓ | 0.1089 | $+34.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.60 | YES ✗ | 0.3600 | $-20.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.96 | YES ✓ | 0.0016 | $+92.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.74 | YES ✓ | 0.0676 | $+48.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.01 | NO ✓ | 0.0001 | $+98.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.39 | NO ✓ | 0.1521 | $+22.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.09 | NO ✓ | 0.0081 | $+82.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.62 | YES ✓ | 0.1444 | $+24.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.60 | YES ✓ | 0.1600 | $+20.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.43 | NO ✓ | 0.1849 | $+14.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.74 | YES ✓ | 0.0676 | $+48.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.82 | YES ✓ | 0.0324 | $+64.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.01 | NO ✓ | 0.0000 | $+99.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+99.80 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.06 | NO ✓ | 0.0036 | $+88.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.11 | NO ✗ | 0.7921 | $-78.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

