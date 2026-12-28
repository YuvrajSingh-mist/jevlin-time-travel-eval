# Multi-Model Comparison

| Model | `no_search` Brier (P&L) | `dated_search` Brier (P&L) | `live_search` Brier (P&L) | Leakage Gap (Δ Brier) |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` (minimal) | 0.4446 ($-56) | 0.1914 ($+324) | 0.0355 ($+774) | +0.1559 |
| `gpt-6-luna` (high) | 0.2686 ($+154) | 0.1632 ($+380) | 0.1241 ($+555) | +0.0391 |
| `gpt-6-luna` (low) | 0.3189 ($+100) | 0.1643 ($+372) | 0.1380 ($+524) | +0.0263 |
| `gpt-4.1-mini` | 0.4473 ($-134) | 0.1331 ($+474) | 0.1421 ($+536) | -0.0090 |

![Multi-Model Brier Comparison](model_comparison.svg)

