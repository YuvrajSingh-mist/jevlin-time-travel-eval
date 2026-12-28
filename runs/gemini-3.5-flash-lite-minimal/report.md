# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T18:23:29.480589+00:00
- **Mode:** llm_eval
- **Model:** gemini-3.5-flash-lite
- **Questions:** 10

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 40% | 0.4446 | 2.5051 | 0.5554 | $-56.00 | $-200.00 |
| `dated_search` | 70% | 0.1914 | 0.5557 | 0.8086 | $+324.00 | $+400.00 |
| `live_search` | 100% | 0.0355 | 0.1370 | 0.9645 | $+774.00 | $+1,000.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** 0.1559
- **search_leakage_pnl_weighted_delta:** 450.0
- **search_leakage_pnl_flat_delta:** 600.0
- **memory_vs_coinflip_brier_delta:** -0.1946
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.00 | NO ✗ | 1.0000 | $-100.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.00 | NO ✗ | 1.0000 | $-100.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.50 | YES ✗ | 0.2500 | $+0.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.08 | NO ✓ | 0.0064 | $+84.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.65 | YES ✓ | 0.1225 | $+30.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.55 | YES ✗ | 0.3025 | $-10.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.95 | YES ✓ | 0.0025 | $+90.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.48 | NO ✓ | 0.2304 | $+4.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.12 | NO ✗ | 0.7744 | $-76.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.35 | NO ✗ | 0.4225 | $-30.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.65 | YES ✓ | 0.1225 | $+30.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.57 | YES ✓ | 0.1849 | $+14.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

