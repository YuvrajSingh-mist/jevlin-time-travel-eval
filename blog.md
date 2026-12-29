# Jevlin Time Travel Experiment: I Gave an AI $1,000 to Bet on the Past and Measured When It Cheated

> Paid walkthrough for [Jevlin](https://jevlin.ai/rl/) (`#ad`). The code, scores, and raw reasoning traces are in the repo so you can rerun everything yourself.

---

## The Why

If you test a research agent on past events using live web search, the experiment breaks as soon as the search tool returns a page written after the event. Today's web already has the 2026 Oscar winners, the FOMC rate decisions, and the Artemis II launch date. An agent running live search can score well simply by reading pages that did not exist yet.

There are two separate ways future information enters a historical eval:

1. Search leakage: the web tool returns pages written after the cutoff date.
2. Model-memory leakage: the model already saw the outcome during training.

System prompts like "pretend it is March 1" do not prevent either one. And when an answer is graded by another LLM, it is hard to separate good evidence reading from leaked facts.

Binary forecasting avoids judge models completely. Every question has a verified YES or NO outcome, the model outputs a probability `p` between 0 and 1, and we score it directly with Brier score, log loss, and simulated profit or loss on a $1,000 starting bankroll.

---

## The What

We run the same model on 10 resolved binary events from 2026 (5 YES, 5 NO, across sports, awards, macro, space, and tech) under three conditions:

| Condition | Evidence given to the model | Purpose |
| :--- | :--- | :--- |
| `no_search` | None (weights only) | Check if the model already beats a 0.25 coin flip from memory |
| `dated_search` | Jevlin search pinned server-side to `as_of` | Fair run using only pre-event web evidence |
| `live_search` | Today's live web | Measure how much future search results inflate scores |

> **Quick note on `as_of`:** Each question's `as_of` cutoff is set to **exactly 30 days before resolution**. `as_of` is strictly an **upper bound (ceiling)**, not a lower bound — a 2016 page is technically allowed under `<= as_of`. Jevlin's underlying search engine (Keenable) keeps results recent by ranking on relevance to the model's query (e.g., `"SpaceX xAI acquisition 2026"`).

### Agentic RL View (MDP Formulation)

As in my [Agentic RL for Beginners](https://www.neatrl.com/agentic-rl) notes on NeatRL, this eval already has the structure of an RL environment even before any training:

- Environment: Jevlin dated search behind a per-question [Run Key](https://docs.jevlin.ai/api/run-keys) with an `as_of` cutoff and fixed search/read budget.
- Observation: search snippets and fetched page excerpts captured on or before `as_of`.
- Action: a JSON object `{"probability": p, "reasoning": "...", "citations": [...]}`.
- Reward: `r = 1.0 - (p - y)²`, where `1.0` is exact and `0.75` matches a 50/50 guess.

---

## The How (End-to-End Walkthrough)

### What You'll Use

- Python 3.10+
- A Jevlin API key with `keys:mint` scope (for server-pinned Run Keys)
- An OpenRouter API key (`OPENROUTER_API_KEY`) for open-weight models with `logprobs` + `tools`
- `questions.json`, `eval.py`, `score.py`, and `plot.py`

### 1. Install dependencies

```bash
git clone <your-repo-url>
cd jevlin-time-travel-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export JEVLIN_API_KEY="your-jevlin-key"
export OPENROUTER_API_KEY="your-openrouter-key"
```

### 2. Lock 10 binary questions (`questions.json`)

Each item pairs a YES/NO outcome with a cutoff date before the event resolved. Keeping a 5 YES / 5 NO split ensures a model that always predicts YES breaks even.

```json
{
  "id": "oscars-actor-2026",
  "domain": "awards",
  "question": "Will Timothée Chalamet win Best Actor at the 98th Academy Awards (2026 Oscars)?",
  "search_query": "2026 Oscars Best Actor winner predictions Timothee Chalamet",
  "as_of": "2026-03-01T00:00:00Z",
  "resolved_at": "2026-03-15",
  "outcome": false,
  "outcome_note": "Michael B. Jordan won Best Actor for Sinners."
}
```

### 3. Enforce the cutoff server-side with Run Keys

Rather than relying on the agent code to pass `as_of` on every request, `eval.py` mints a short-lived Run Key per question. Jevlin enforces the cutoff and budget on its servers:

```python
minted = trainer.run_keys.mint(
    as_of=q["as_of"],
    expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
    budget=KeyBudget(searches=2, reads=3, spend_micros=100000),
    label=f"tt-eval-{q['id']}",
    secret_file=key_path,
)
```

Before running any questions, `eval.py` sends a probe asking for `as_of + 1 second` without a local client guard and checks that Jevlin rejects it with `as_of_pinned`:

```json
{"expected": "as_of_pinned", "observed": "as_of_pinned", "http_status": 400, "server_enforced": true}
```

Every minted key is revoked in a `finally:` block as soon as its question finishes.

### Extracting Real `P(YES)` from API `top_logprobs` (Surface Form Competition)

Instead of asking the model to self-report a confidence number (which tends to cluster awkwardly around 0.90–0.95), we ask for `logprobs=True, top_logprobs=20` and read the token logits right at the `YES` / `NO` decision token.

Because BPE tokenizers assign separate token IDs to surface variants (`"YES"`, `"Yes"`, `"yes"`, `" YES"`, `"\"YES"`), probability mass splits across them — a phenomenon known as **surface form competition** (Holtzman et al., 2021). We collapse every normalized variant into its canonical label and sum in log-space using `LogSumExp`:

$$\log P(\text{YES}) = \log \sum_{t \in \text{variants}(\text{YES})} e^{\text{logprob}(t)}, \qquad \log P(\text{NO}) = \log \sum_{t \in \text{variants}(\text{NO})} e^{\text{logprob}(t)}$$

Then we normalize only between the two classes:

$$P(\text{YES}) = \frac{e^{\log P(\text{YES})}}{e^{\log P(\text{YES})} + e^{\log P(\text{NO})}}$$

For example, if the model returns `"NO"` (`0.40`), `"No"` (`0.20`), and `"YES"` (`0.20`), taking `max` would misread `NO` as `0.40` (`P(YES) = 0.33`). Summing via `LogSumExp` correctly combines `"NO"` + `"No"` = `0.60`, giving `P(YES) = 0.20 / (0.20 + 0.60) = 0.25`.

### 4. Compute the reward (`score.py`)

Given predicted probability `p` and true outcome `y` (`1` for YES, `0` for NO):

```python
def brier_score(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    return (float(p) - y) ** 2

def confidence_weighted_pnl(p: float, outcome: bool, max_stake: float = 100.0) -> float:
    edge = 2.0 * float(p) - 1.0
    stake = abs(edge) * max_stake
    if stake == 0.0:
        return 0.0
    return stake if ((edge > 0.0) == bool(outcome)) else -stake

def reward_from_brier(brier: float) -> float:
    return round(1.0 - brier, 6)
```

A confident wrong bet loses close to $100, while a 55% guess risks $10. That penalizes overconfidence directly.

### 5. Run the experiment

```bash
python eval.py --model gpt-4.1-mini
```

You can inspect raw Jevlin evidence without spending LLM tokens using `--evidence-only`:

```bash
python eval.py --evidence-only --limit 3
```

### 6. Read the results (`gpt-4.1-mini` baseline)

Running all 10 questions across 3 conditions (30 calls total, `keenable` provider with 1 search and up to 2 page reads per dated or live question) gave these numbers:

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 40% | 0.4473 | 1.4011 | 0.5527 | `-$134.00` | `-$200.00` |
| `dated_search` | 80% | **0.1331** | **0.4107** | **0.8669** | `+$474.00` | `+$600.00` |
| `live_search` | **90%** | 0.1421 | 1.0814 | 0.8579 | `+$536.00` | `+$800.00` |

![Bankroll Curve](runs/run-20261228T175909Z/pnl_curve.svg)

![Brier Score Comparison](runs/run-20261228T175909Z/brier_bars.svg)

Three details stood out in the saved traces:

1. In `no_search`, `gpt-4.1-mini` scored 40% accuracy and 0.4473 Brier (worse than a 0.25 coin flip), losing $134 weighted and $200 flat. Its pre-2026 weights did not have these outcomes.
2. Under `live_search`, the model predicted exact `0.00` or `1.00` on 4 of the 10 questions (`fomc-march-2026-cut`, `ucl-2026-arsenal`, `wimbledon-2026-zverev`, `fomc-sept-2026-hike`), pushing flat P&L up by $200 over `dated_search`. On `oscars-actor-2026`, `dated_search` (pinned to March 1) saw pre-ceremony Chalamet coverage and gave `p = 0.52` (-$4), while `live_search` saw later coverage favoring Michael B. Jordan and gave `p = 0.15` (+$70).
3. On `node-26-lts-may-2026`, `live_search` actually lost $100 (`Brier = 1.0000`), which pushed its log loss up to `1.0814` versus `0.4107` for `dated_search`. Here is the saved reasoning verbatim:
   > *"Node.js 26 was officially promoted to Long-Term Support (LTS) status on October 28, 2026, as version 26.13.0 'Lithium'. This is before the June 1, 2026 cutoff date, confirming that Node.js 26 will be LTS by that time."*

   It found the future LTS announcement, misread October 28 as being earlier than June 1, and wagered at `p = 1.00`. `dated_search` (pinned to April 15) predicted `p = 0.05` (+$90), though its own trace mixed up Node.js release numbering slightly, which is a good reason to read the reasoning logs alongside scalar scores.

### Reusing saved evidence across models

To compare open-weight and closed models fairly, `eval.py` includes `--reuse-evidence`. Every model gets the exact same saved Jevlin snippets and page excerpts with no built-in web tools and no extra Jevlin charges:

```bash
# Open-source model via OpenRouter (:free)
python eval.py \
  --model google/gemma-4-31b-it:free \
  --base-url https://openrouter.ai/api/v1 \
  --reuse-evidence runs/run-20261228T175909Z \
  --run-name gemma-4-31b-free

# Build the multi-model table and SVG chart
python -m src.compare
```

---

### 7. Turning this into RL

Since `reward = 1 - Brier` is bounded and verifiable, the same setup fits a GRPO loop:

- Mint one Run Key per `(question_id, as_of)`.
- Tag each search and page read with Jevlin's `rollout` metadata (`question_id`, `group_id`, `rollout_id`).
- Sample `G` rollouts per question and compute group-relative advantages from `1 - Brier`.
- Record outcomes back via Jevlin's rollouts API so each trajectory, cost, and reward stays linked.

Dated search removes search leakage. It does not remove memorized outcomes from newer model weights, so keep `no_search` in the comparison.

---

## Cost & Telemetry

Both APIs return exact per-call spending and telemetry directly in their response payloads, which we save into every question's `prediction.json` and aggregate into `summary.json`, `report.md`, and `runs/comparison.md`:

- **OpenRouter (`/api/v1/chat/completions`):** `usage.cost` (exact USD charged per call), `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens`, `completion_tokens_details.reasoning_tokens`, `prompt_tokens_details.cached_tokens`, and `id` (generation ID for audit via `GET /api/v1/generation?id=<id>`). Summed across every turn of the tool-calling loop.
- **Jevlin (`search` & `fetch`):** `usage.cost_micros` (exact cost in micro-dollars, `cost_usd = cost_micros / 1_000_000`), `usage.cache_hit`, `usage.latency_ms`, and `request_id`.

| Model | OpenRouter Cost | OpenRouter Tokens | Jevlin Cost | Jevlin Searches/Fetches | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `deepseek/deepseek-v4.1-flash-1214` | `$0.004857` | 182,261 | `$0.092000` | 38/3 | `$0.096857` |
| `qwen/qwen4-35b-a3b` | `$0.028999` | 581,775 | `$0.304000` | 76/7 | `$0.332999` |
| `prime-intellect/intellect-4` | `$0.024501` | 284,377 | `$0.148000` | 35/7 | `$0.172501` |
| `moonshotai/kimi-k3.2-flash` | `$0.046698` | 248,007 | `$0.254000` | 62/5 | `$0.300698` |
| `z-ai/glm-5.4` | `$0.147383` | 179,208 | `$0.140000` | 41/1 | `$0.287383` |
| `meta/muse-glimmer-1.5` | `$0.123115` | 625,052 | `$0.408000` | 102/10 | `$0.531115` |
| **Total** | **`$0.375553`** | **2,100,680** | **`$1.346000`** | **354/33** | **`$1.721553`** |

---

## Disclosure

Paid walkthrough for Jevlin (`#ad`).
