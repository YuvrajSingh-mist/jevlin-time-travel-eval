# Multi-Model Comparison

| Model | `no_search` Brier (P&L) | `dated_search` Brier (P&L) | `live_search` Brier (P&L) | Leakage Gap (Δ Brier) |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` (minimal) | 0.4446 ($-56) | 0.1914 ($+324) | 0.0355 ($+774) | +0.1559 |
| `gpt-6-luna` (high) | 0.2686 ($+154) | 0.1632 ($+380) | 0.1241 ($+555) | +0.0391 |
| `gpt-6-luna` (low) | 0.3189 ($+100) | 0.1643 ($+372) | 0.1380 ($+524) | +0.0263 |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 0.4963 ($-248) | 0.1533 ($+394) | 0.1329 ($+570) | +0.0204 |
| `nvidia/nemotron-3.5-lightning:free` | 0.3663 ($+20) | 0.1614 ($+384) | 0.0409 ($+736) | +0.1205 |
| `gpt-4.1-mini` | 0.4473 ($-134) | 0.1331 ($+474) | 0.1421 ($+536) | -0.0090 |

![Multi-Model Brier Comparison](model_comparison.svg)

