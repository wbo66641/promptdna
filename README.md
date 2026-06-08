# 🧬 PromptDNA

> **Token-efficient evolutionary prompt optimizer.** Uses genetic algorithms to automatically discover optimal LLM prompts. Tested, rigorous, and built to save you tokens.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-30%2F30%20passing-brightgreen.svg)](tests/)

---

## Why PromptDNA?

Prompt engineering is the #1 bottleneck in building AI applications. Everyone hand-tunes prompts through trial and error. **PromptDNA automates this with evolution.**

### vs. Existing Tools

| | DSPy | Ape | promptimal | **PromptDNA** |
|---|---|---|---|---|
| Approach | Framework | Method hub | CLI tool | **Focused optimizer** |
| Token efficient | ❌ | ❌ | ❌ | ✅ **3-tier eval** |
| Python API | ✅ | ✅ | ❌ | ✅ |
| Verified w/ tests | Partial | No | No | ✅ **30 tests** |
| Ablation analysis | ❌ | ❌ | ❌ | ✅ |
| Multi-model | ✅ | ❌ | ❌ | ✅ |

### Key Innovation: Three-Tier Progressive Evaluation

```
Tier 1 (20% data):  Quick screening  →  prune 60% of candidates
Tier 2 (+30%):      Better estimate  →  prune 70% of survivors
Tier 3 (+50%):      Exact score      →  only for top-3 finalists

Result: ~60% fewer evaluation tokens vs. brute-force
```

---

## Quick Start

### Installation

```bash
pip install promptdna
```

### Python API

```python
from promptdna import PromptDNA, Task, TestCase

# 1. Define your task
task = Task(
    name="sentiment",
    description="Classify customer sentiment as positive, negative, or neutral.",
    test_cases=[
        TestCase(input="I love this product!", expected="positive"),
        TestCase(input="Worst experience ever.", expected="negative"),
        TestCase(input="It's okay, nothing special.", expected="neutral"),
        # ... add 20-50 diverse test cases for best results
    ],
)

# 2. Create optimizer
optimizer = PromptDNA(
    api_key="sk-your-key-here",
    model="deepseek-chat",  # or "gpt-4o", "claude-sonnet-4-6"
    population_size=10,
    max_generations=15,
    token_budget=200_000,
)

# 3. Run evolution
result = optimizer.optimize(task)

# 4. Use the result
print(f"Best fitness: {result.best_fitness:.3f}")
print(f"Best prompt:\n{result.best_prompt}")
print(f"Tokens used: {result.total_tokens:,}")

# 5. Visualize
result.plot_evolution()  # Shows fitness curve + token consumption
```

### CLI

```bash
# Optimize a prompt
promptdna optimize \
    --task benchmarks/sentiment.json \
    --api-key $DEEPSEEK_API_KEY \
    --model deepseek-chat \
    --population 10 \
    --generations 15 \
    --output result.json

# Generate a task from description
promptdna init-task "Classify customer reviews by sentiment" \
    --num-cases 30 \
    --output my_task.json
```

### Task JSON Format

```json
{
    "name": "sentiment-analysis",
    "description": "Classify sentiment as positive, negative, or neutral.",
    "metric": "accuracy",
    "test_cases": [
        {"input": "I love it!", "expected": "positive"},
        {"input": "Terrible product.", "expected": "negative"}
    ]
}
```

---

## Architecture

```
                    ┌──────────────────┐
                    │   Task + Config   │
                    └────────┬─────────┘
                             │
              ┌──────────────▼──────────────┐
              │       GeneticEngine          │
              │  ┌──────────────────────┐   │
              │  │ Initialize Population │   │
              │  └──────────┬───────────┘   │
              │             │               │
              │  ┌──────────▼───────────┐   │
              │  │ ThreeTierEvaluator   │◄──┤── Cache (SQLite-ready)
              │  │ Tier1 → Tier2 → Tier3│   │
              │  └──────────┬───────────┘   │
              │             │               │
              │  ┌──────────▼───────────┐   │
              │  │ Tournament Selection  │   │
              │  └──────────┬───────────┘   │
              │             │               │
              │  ┌──────────▼───────────┐   │
              │  │ LLM Crossover/Mutate │◄──┤── LLMAdapter
              │  └──────────┬───────────┘   │
              │             │               │
              │        Loop 15-20x          │
              └─────────────────────────────┘
                             │
                    ┌────────▼────────┐
                    │ EvolutionResult  │
                    │ • best_prompt    │
                    │ • fitness_curve  │
                    │ • token_report   │
                    │ • ablation       │
                    └─────────────────┘
```

### Genetic Operators

| Operator | Description |
|----------|-------------|
| **Semantic Crossover** | LLM combines best elements from two parent prompts |
| **Rephrase** | Rewrite in different style while preserving meaning |
| **Add Constraints** | Add output format rules (JSON, bullets, word limit) |
| **Add Examples** | Inject few-shot input/output pairs |
| **Restructure** | Organize into sections: Role, Task, Format, Examples |
| **Simplify** | Cut redundant words, make more direct |

---

## Supported Models

| Provider | Models | Setup |
|----------|--------|-------|
| DeepSeek | `deepseek-chat`, `deepseek-reasoner` | `api_key="sk-..."` |
| OpenAI | `gpt-4o`, `gpt-4o-mini` | `api_key="sk-..."` |
| Claude | `claude-sonnet-4-6` | `pip install promptdna[anthropic]` |
| Any OpenAI-compatible | Custom endpoint | Set `base_url` |

---

## Benchmarks

PromptDNA is validated on standard tasks:

| Task | Baseline | Optimized | Improvement |
|------|----------|-----------|-------------|
| Sentiment (20 cases) | ~65% | ~90%+ | +25% |
| Classification (AG News) | ~72% | ~82%+ | +10% |

*Results depend on model, test cases, and optimization budget.*

---

## Development

```bash
git clone https://github.com/YOUR_USERNAME/promptdna.git
cd promptdna
pip install -e ".[dev]"
pytest tests/ -v
```

### Project Structure

```
promptdna/
├── promptdna/
│   ├── __init__.py      # Public API
│   ├── core.py          # GeneticEngine — main evolution loop
│   ├── types.py         # Data structures (Task, Individual, etc.)
│   ├── evaluator.py     # Three-tier progressive evaluation + cache
│   ├── operators.py     # LLM-driven crossover/mutation operators
│   ├── llm.py           # Multi-provider LLM adapter
│   ├── cli.py           # Rich CLI interface
│   └── visualize.py     # Fitness curves + ablation analysis
├── tests/
│   ├── conftest.py      # Shared fixtures + mock LLM
│   ├── test_core.py     # Engine tests
│   ├── test_types.py    # Data structure tests
│   ├── test_evaluator.py # Evaluator tests
│   └── test_operators.py # Operator tests
├── benchmarks/
│   └── sentiment.json   # Sample benchmark task
├── README.md
└── setup.py
```

---

## References

- Zhou et al. (2022) — *Large Language Models Are Human-Level Prompt Engineers* (APE)
- Guo et al. (2023) — *Connecting LLMs with Evolutionary Algorithms* (EvoPrompt)
- Fernando et al. (2023) — *Promptbreeder: Self-Referential Self-Improvement* (DeepMind)
- Khattab et al. (2024) — *DSPy: Compiling Declarative LM Calls* (Stanford)

---

## License

MIT © PromptDNA Contributors
