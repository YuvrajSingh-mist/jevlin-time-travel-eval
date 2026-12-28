# Time-Travel Calibration & Leakage Eval — Run Report

- **Recorded:** 2026-12-28T17:59:09.179660+00:00
- **Mode:** llm_eval
- **Model:** gpt-4.1-mini
- **Questions:** 10

- **Server-side Run Key check:** `as_of_pinned` (HTTP 400, enforced=True)

## Leaderboard

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 40% | 0.4473 | 1.4011 | 0.5527 | $-134.00 | $-200.00 |
| `dated_search` | 80% | 0.1331 | 0.4107 | 0.8669 | $+474.00 | $+600.00 |
| `live_search` | 90% | 0.1421 | 1.0814 | 0.8579 | $+536.00 | $+800.00 |

## Leakage & Contamination Signals

- **search_leakage_brier_delta:** -0.009
- **search_leakage_pnl_weighted_delta:** 62.0
- **search_leakage_pnl_flat_delta:** 200.0
- **memory_vs_coinflip_brier_delta:** -0.1973
- **memory_signal_note:** Positive delta means the no-search model beat a 50/50 coin flip — a signal of possible training-data contamination or strong priors.

## Charts

![Bankroll Curve](pnl_curve.svg)

![Brier Score Comparison](brier_bars.svg)

## Per-Question Breakdown

### `no_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.03 | NO ✗ | 0.9409 | $-94.00 | 0/0 |
| `oscars-actor-2026` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 0/0 |
| `oscars-picture-2026` | YES | 0.05 | NO ✗ | 0.9025 | $-90.00 | 0/0 |
| `fomc-march-2026-cut` | NO | 0.30 | NO ✓ | 0.0900 | $+40.00 | 0/0 |
| `artemis-ii-april-launch` | YES | 0.30 | NO ✗ | 0.4900 | $-40.00 | 0/0 |
| `node-26-lts-may-2026` | NO | 0.85 | YES ✗ | 0.7225 | $-70.00 | 0/0 |
| `ucl-2026-arsenal` | NO | 0.12 | NO ✓ | 0.0144 | $+76.00 | 0/0 |
| `wimbledon-2026-zverev` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 0/0 |
| `world-cup-2026-spain` | YES | 0.07 | NO ✗ | 0.8649 | $-86.00 | 0/0 |
| `fomc-sept-2026-hike` | YES | 0.35 | NO ✗ | 0.4225 | $-30.00 | 0/0 |

### `dated_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.65 | YES ✓ | 0.1225 | $+30.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.52 | YES ✗ | 0.2704 | $-4.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.99 | YES ✓ | 0.0001 | $+98.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.25 | NO ✓ | 0.0625 | $+50.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.05 | NO ✓ | 0.0025 | $+90.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.15 | NO ✗ | 0.7225 | $-70.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 0.65 | YES ✓ | 0.1225 | $+30.00 | 1/2 |

### `live_search`

| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `super-bowl-lx-seahawks` | YES | 0.60 | YES ✓ | 0.1600 | $+20.00 | 1/2 |
| `oscars-actor-2026` | NO | 0.15 | NO ✓ | 0.0225 | $+70.00 | 1/2 |
| `oscars-picture-2026` | YES | 0.80 | YES ✓ | 0.0400 | $+60.00 | 1/2 |
| `fomc-march-2026-cut` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `artemis-ii-april-launch` | YES | 0.85 | YES ✓ | 0.0225 | $+70.00 | 1/2 |
| `node-26-lts-may-2026` | NO | 1.00 | YES ✗ | 1.0000 | $-100.00 | 1/2 |
| `ucl-2026-arsenal` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `wimbledon-2026-zverev` | NO | 0.00 | NO ✓ | 0.0000 | $+100.00 | 1/2 |
| `world-cup-2026-spain` | YES | 0.58 | YES ✓ | 0.1764 | $+16.00 | 1/2 |
| `fomc-sept-2026-hike` | YES | 1.00 | YES ✓ | 0.0000 | $+100.00 | 1/2 |

