# I Gave an AI $1,000 to Bet on the Past — and Measured When It Cheated

> A hands-on, end-to-end walkthrough of building a **time-travel calibration & leakage eval** with [Jevlin Time Machine](https://jevlin.ai/rl/), server-pinned [Run Keys](https://docs.jevlin.ai/api/run-keys), and pure-math rewards you can plug straight into Agentic RL.

---

## The Why

If you evaluate a research or forecasting agent on past events using live web search, your benchmark is lying to you.

Today's web already knows who won Best Picture, whether the Fed cut rates, and which rocket launched on time. A mediocre agent with live search looks like a genius—not because it reasoned well, but because it read the ending.

There are **two completely different ways** an agent can cheat on a historical eval:

1. **Search leakage** — the web tool returns a page written *after* the event cutoff.
2. **Model-memory leakage** — the outcome is already baked into the LLM's weights.

Most benchmarks ignore both, or try to fix them with a polite system prompt like *"pretend it's March 1."* Prompts don't enforce time. And fuzzy LLM-as-judge rubrics make it hard to tell whether a "good" answer actually respected its evidence.

So we flip the problem into a domain where **verifiable rewards come for free**: calibrated binary forecasting (`p ∈ [0, 1]` against a verified YES/NO outcome). Every single run gets an exact Brier score, a simulated dollar P&L on a $1,000 bankroll, and an RL-ready scalar reward `1 - Brier`.

---

## The What

We evaluate the **same LLM** on **10 resolved binary events from 2026** (5 YES, 5 NO, spread across sports, awards, macro, space, and tech) under three conditions:

| Condition | Evidence given to the model | Purpose |
| :--- | :--- | :--- |
| `no_search` | None (weights only) | **Contamination diagnostic** — beats a 0.25 coin flip? It remembers. |
| `dated_search` | Jevlin search pinned server-side to `as_of` | **Fair eval** — sees only pre-event web evidence. |
| `live_search` | Today's live web | **Cheating ceiling** — quantifies search leakage directly. |

### Agentic RL View (MDP Formulation)

Even before training a model, this eval is already shaped like an RL environment:

- **Environment:** Jevlin dated search backed by a per-episode **Run Key** (`as_of` cutoff + strict search/read/spend budget).
- **Observation:** Ranked search snippets and fetched excerpts captured on or before `as_of`.
- **Action:** A structured JSON prediction `{"probability": p, "reasoning": "...", "citations": [...]}`.
- **Reward:** `r = 1.0 - (p - y)²` (shifted Brier score in `[0, 1]`, where `1.0` is perfect and `0.75` is a 50/50 coin flip).

---

## The How (End-to-End Walkthrough)

### What You'll Use

- **Python 3.10+**
- **Jevlin API key** with `keys:mint` scope (for server-pinned Run Keys)
- **Any OpenAI-compatible LLM key** (`OPENAI_API_KEY`, OpenRouter, Gemini OpenAI-compat, or local Ollama)
- Three small files: `questions.json`, `eval.py`, `score.py`, plus `plot.py` for zero-dependency SVG charts

---

### 1. Install dependencies

```bash
git clone <your-repo-url>
cd jevlin-time-travel-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Export your keys:

```bash
export JEVLIN_API_KEY="your-jevlin-key"
export OPENAI_API_KEY="your-llm-key"
```

---

### 2. Inspect the dataset (`questions.json`)

Each entry locks a binary question to a date **before** its resolution, with a balanced 5 YES / 5 NO split so an "always bet YES" bot breaks even:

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

---

### 3. Enforce time server-side with Run Keys

Instead of trusting the agent's code to pass `as_of` on every call, `eval.py` mints a short-lived **Run Key** per question. The key itself locks the cutoff and budget on Jevlin's servers:

```python
minted = trainer.run_keys.mint(
    as_of=q["as_of"],
    expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
    budget=KeyBudget(searches=2, reads=3, spend_micros=100000),
    label=f"tt-eval-{q['id']}",
    secret_file=key_path,
)
```

Before scoring anything, `eval.py` runs a **hostile probe**: it deliberately sends a request asking for `as_of + 1 second` without a local client guard and asserts that Jevlin rejects it with `as_of_pinned`. Every minted key is revoked in a `finally:` block.

---

### 4. Define the verifiable reward (`score.py`)

No judge model, no vibes. Given probability `p` and true binary outcome `y ∈ {0, 1}`:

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

A confident wrong bet loses close to `$100`; a humble 55% guess risks only `$10`. That turns calibration—something that feels subjective—into a clean, differentiable reward signal.

---

### 5. Run the experiment

```bash
python eval.py --model gpt-4.1-mini
```

You can also swap in any OpenAI-compatible provider:

```bash
python eval.py \
  --model google/gemini-2.5-flash \
  --base-url https://openrouter.ai/api/v1
```

Or inspect the raw Jevlin evidence first without spending LLM tokens:

```bash
python eval.py --evidence-only --limit 3
```

---

### 6. Read the real results (`gpt-4.1-mini` baseline)

Here is what actually happened when we ran all 10 verified 2026 questions across all 3 conditions (30 episodes total, exact Jevlin `keenable` search + 2 page fetches per dated/live question, server-side `as_of_pinned` probe passed with HTTP 400):

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 40% | 0.4473 | 1.4011 | 0.5527 | `-$134.00` | `-$200.00` |
| `dated_search` | 80% | **0.1331** | **0.4107** | **0.8669** | `+$474.00` | `+$600.00` |
| `live_search` | **90%** | 0.1421 | 1.0814 | 0.8579 | `+$536.00` | `+$800.00` |

![Bankroll Curve](runs/run-20261228T175909Z/pnl_curve.svg)

![Brier Score Comparison](runs/run-20261228T175909Z/brier_bars.svg)

Three things jump right off the page:

1. **Zero memory contamination in `no_search`:** `gpt-4.1-mini` scored **40% accuracy**, **0.4473 Brier** (worse than a 0.25 coin flip), and lost **`$134`**. Its pre-2026 weights genuinely didn't know these outcomes.
2. **Search leakage inflates P&L by `+$200` flat (`+$62` weighted):** With `live_search`, the model hit literal `p = 0.00` or `1.00` (`Brier = 0.0000`) on **4 out of 10 questions** (`fomc-march-2026-cut`, `ucl-2026-arsenal`, `wimbledon-2026-zverev`, `fomc-sept-2026-hike`). On `oscars-actor-2026`, `dated_search` (March 1) saw Chalamet frontrunner buzz and bet **`p = 0.52` (`-$4`)**, while `live_search` saw later coverage favoring Michael B. Jordan and bet **`p = 0.15` (`+$70`)**.
3. **The unexpected twist on `node-26-lts-may-2026`:** `live_search` actually **lost `$100` (`Brier = 1.0000`)**—destroying its log loss (`1.0814` vs `0.4107`)! Why? Reading the saved reasoning directly:
   > *"Node.js 26 was officially promoted to Long-Term Support (LTS) status on October 28, 2026, as version 26.13.0 'Lithium'. This is before the June 1, 2026 cutoff date, confirming that Node.js 26 will be LTS by that time."*

   It retrieved the future LTS announcement, mis-compared October 28 against June 1, and wagered everything with `p = 1.00`. Meanwhile, `dated_search` (with Jevlin's Run Key pinned to April 15) saw the pre-release schedule and bet **`p = 0.05` (`+$90`)**—earning the right answer for the right temporal context.

*(Note: `dated_search` also got `node-26-lts-may-2026` right for a slightly confused reason about Node.js 26 vs 25/27 release numbering—a great reminder to always inspect reasoning traces alongside scalar rewards!)*

### Reusing the Exact Same Evidence for Open vs. Closed Models

To compare models fairly without provider search differences or extra Jevlin spend, `eval.py` supports `--reuse-evidence`. Every model gets the **exact same saved Jevlin snippets and excerpts** (no built-in web tools):

```bash
# Open-source model via OpenRouter (:free)
python eval.py \
  --model google/gemma-4-31b-it:free \
  --base-url https://openrouter.ai/api/v1 \
  --reuse-evidence runs/run-20261228T175909Z \
  --run-name gemma-4-31b-free

# Free-tier Gemini via Google AI Studio OpenAI-compat endpoint
python eval.py \
  --model gemini-2.5-flash \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --reuse-evidence runs/run-20261228T175909Z \
  --run-name gemini-2.5-flash

# Generate multi-model leaderboard + SVG chart
python compare.py
```

---

### 7. Where to go next (turning this into RL)

Because `reward = 1 - Brier` is scalar, bounded, and verifiable, this exact environment drops cleanly into a GRPO training loop:

- Mint one Run Key per question/cutoff.
- Tag each search and read with Jevlin's `rollout` metadata (`question_id`, `group_id`, `rollout_id`).
- Generate `G` rollouts per question and compute group-relative advantages over `1 - Brier`.
- Record outcomes back via Jevlin's rollouts API to keep every trajectory reproducible alongside its exact reward and search cost.

---

## Disclaimer

This post was written as a paid walkthrough for Jevlin (`#ad`). The code, scoring math, and limitations—especially model-memory contamination—are shared directly so you can reproduce or challenge every number yourself.
