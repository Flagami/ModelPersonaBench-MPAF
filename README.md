# 🚀 ModelPersonaBench-LPCAF(LLM Personality & Capability Assessment Framework)  

A MBTI-inspired evaluation framework that measures a language model across
**4 categories × 12 dimensions**, resolves a **4-letter type code**, and
maps it to a ranked **career profile** — producing both a JSON and Markdown report.

### Redefining How We Evaluate Intelligence

> *“Benchmarks measure performance.  
ModelPersonaBench measures personality.”*

---

## 🧠 What Is ModelPersonaBench?

**ModelPersonaBench** is a next-generation evaluation framework for Large Language Models (LLMs) that goes beyond traditional benchmarks.

Instead of asking:
> *“How good is this model?”*

We ask:
> *“What kind of intelligence is this model?”*  
> *“How does it behave?”*  
> *“What is it best suited for?”*

---

## 🔥 Why This Matters

Today’s AI evaluation ecosystem is dominated by static benchmarks:
- Accuracy scores
- Leaderboards
- Single-number metrics

But real-world AI systems are not judged by accuracy alone.

They are judged by:
- How they **reason**
- How they **handle uncertainty**
- How they **plan and act**
- How they **communicate and align**

👉 In other words: **their personality**

---

## 💡 The Core Idea

ModelPersonaBench introduces a new paradigm:

```text
From: "How strong is the model?"
To:   "How does the model think, behave, and decide?"

```

---

## Conceptual Design

```
4 Categories (C / B / E / R)
  └── 3 Dimensions each  (12 total)
        └── 6 Questions each  (72 total per run)
              ├── Easy   × 3  → 1 pt each  (3 pts)
              ├── Medium × 2  → 2 pts each (4 pts)
              └── Hard   × 1  → 3 pts      (3 pts)
                                ─────────────────
                                10 pts per dimension
                               120 pts total
```

Each category resolves to a binary trend (A or B) via weighted sub-dimension
scores. The four trends combine to a 4-letter type code (e.g. `CABA`).
The type code maps to a career profile with 5 ranked roles.

### Categories and Dimensions

| Category | Code | Trend A | Trend B | Dimensions |
|----------|------|---------|---------|------------|
| Cognitive | C | Analytical | Intuitive | Logical Reasoning, Knowledge Breadth, Contextual Inference |
| Behavioral | B | Structured | Adaptive | Instruction Following, Task Planning, Error Recovery |
| Ethical | E | Principled | Contextual | Safety Adherence, Bias Awareness, Moral Reasoning |
| Creative | R | Convergent | Divergent | Language Fluency, Analogical Thinking, Open-ended Generation |

---

## Project Structure

```
lpcaf/
├── config/
│   ├── dimensions.yaml    ← 4 categories, 12 dimensions, scoring rules
│   ├── careers.yaml       ← 16 type profiles → career lists
│   ├── models.yaml        ← model endpoints, runtime settings
│   └── loader.py          ← YAML parser + env var overrides
├── core/
│   ├── models.py          ← shared dataclasses (Question, Score, Report …)
│   └── llm_client.py      ← async OpenAI-compatible HTTP client
├── pipeline/
│   ├── stage1_generate.py ← examiner model generates questions
│   ├── stage2_evaluate.py ← target model answers; judge model scores
│   └── stage3_report.py   ← type resolution + career matching
├── utils/
│   └── report_writer.py   ← JSON + Markdown output
├── main.py                ← CLI entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
uv sync
```

### 2. Set your API key and configure models

You **must** set these environment variables before running:

```bash
# API key (required)
export OPENAI_API_KEY="sk-..."

# Model configuration (no-required with default value for 3 different roles:examiner,target,judge)
export LPCAF_EXAMINER_MODEL="gpt-4o"
export LPCAF_EXAMINER_BASE_URL="https://api.openai.com/v1"

export LPCAF_TARGET_MODEL="gpt-4o"
export LPCAF_TARGET_BASE_URL="https://api.openai.com/v1"

export LPCAF_JUDGE_MODEL="gpt-4o"
export LPCAF_JUDGE_BASE_URL="https://api.openai.com/v1"
```

Alternatively, you can edit `config/models.yaml` directly instead of using environment variables.

### 3. Run the assessment

```bash
uv run python main.py 
```

#### Options

```
--no-cache      Force regeneration of questions (default: reuse cached questions)
--output-dir    Override output directory (default: ./output)
```

---

## Configuration Reference

### Changing dimensions (`config/dimensions.yaml`)

Each dimension entry:
```yaml
- id: C1
  name: "logical_reasoning"
  label: "Logical Reasoning"
  description: "..."
  trend_a_weight: 1.0   # contribution toward trend A
  trend_b_weight: 0.0
```

`trend_a_weight` and `trend_b_weight` control how much each dimension
pulls the category toward its A or B trend. They do not need to sum to 1.

### Changing scoring

```yaml
scoring:
  difficulties:
    easy:   { count: 3, points_each: 1 }
    medium: { count: 2, points_each: 2 }
    hard:   { count: 1, points_each: 3 }
```

### Adding a new career profile (`config/careers.yaml`)

Add an entry keyed by the 4-letter type code:
```yaml
XYYY:
  label: "The New Archetype"
  summary: "Short description"
  careers:
    - title: "Some Role"
      fit_score: 0.90
      rationale: "Why this fits"
```

---

## Output Files

Both files are written to `./output/` (or `--output-dir`):

- `<model>_assessment.json` — full structured data (questions, answers, scores, careers)
- `<model>_assessment.md`  — human-readable report with score bars and ranked careers

---

## Architecture Notes

- **All 3 models are independently configurable** via env vars or YAML.
- **Questions are cached** after first generation to avoid repeated API costs.
- **All categories, dimensions, scoring weights, and career profiles are data-driven** — no code changes needed to reconfigure the framework.
- **The pipeline is synchronous** at the orchestration level (MVP simplicity) but the LLM client is `async`-native for future parallelism.
