"""Three-tier evaluation engine — token-efficient prompt scoring with caching."""

from __future__ import annotations

import hashlib
import json
from typing import Callable

from promptdna.llm import LLMAdapter, LLMResponse
from promptdna.types import Individual, Task, TestCase, Metric


class Evaluator:
    """Three-tier progressive evaluator with result caching.

    Tier 1 (20% test cases): Quick screening — eliminate obvious losers.
    Tier 2 (+30%, total 50%): Better estimate for promising candidates.
    Tier 3 (+50%, total 100%): Exact score for top-N finalists.

    Cache key: (prompt_hash, test_case_hash) → model_output
    This avoids re-evaluating the same (prompt, input) pair.
    """

    def __init__(self, llm: LLMAdapter, cache: dict | None = None):
        self.llm = llm
        self._cache: dict[str, str] = cache or {}
        self._eval_prompt = (
            "You are a strict evaluator. Given an instruction (the prompt being tested) "
            "and an input, generate the output that a model following that instruction "
            "would produce. Be precise and consistent."
        )

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _cache_key(self, prompt: str, test_input: str) -> str:
        return f"{self._hash(prompt)}:{self._hash(test_input)}"

    def _run_prompt(self, prompt: str, test_input: str) -> str:
        """Execute a prompt on a single input, with caching."""
        key = self._cache_key(prompt, test_input)
        if key in self._cache:
            return self._cache[key]

        response = self.llm.generate(
            system_prompt=prompt,
            user_message=test_input,
            temperature=0.0,       # Deterministic for evaluation
            max_tokens=512,
        )
        self._cache[key] = response.content
        return response.content

    def _score_outputs(self, outputs: list[str], expected: list[str],
                       metric: Metric, metric_fn: Callable | None) -> float:
        """Score a list of model outputs against expected outputs."""
        if metric_fn is not None:
            return metric_fn(outputs, expected)

        correct = 0
        for out, exp in zip(outputs, expected):
            if metric == Metric.ACCURACY:
                # Case-insensitive containment match
                if exp.strip().lower() in out.strip().lower():
                    correct += 1
            elif metric == Metric.EXACT_MATCH:
                if out.strip().lower() == exp.strip().lower():
                    correct += 1
            elif metric == Metric.F1:
                # Simplified token-overlap F1
                out_tokens = set(out.lower().split())
                exp_tokens = set(exp.lower().split())
                if not out_tokens or not exp_tokens:
                    if out_tokens == exp_tokens:
                        correct += 1
                    continue
                tp = len(out_tokens & exp_tokens)
                precision = tp / len(out_tokens)
                recall = tp / len(exp_tokens)
                if precision + recall > 0:
                    f1 = 2 * precision * recall / (precision + recall)
                    correct += f1
            elif metric == Metric.SEMANTIC_SIMILARITY:
                # Use LLM-as-judge for semantic similarity
                score = self._llm_judge_similarity(out, exp)
                correct += score
            elif metric == Metric.CUSTOM:
                raise ValueError("CUSTOM metric requires metric_fn")

        return correct / len(outputs) if outputs else 0.0

    def _llm_judge_similarity(self, output: str, expected: str) -> float:
        """Use LLM to judge semantic similarity (0-1). Cost: ~100 tokens."""
        response = self.llm.generate(
            system_prompt=(
                "Rate the semantic similarity between two texts on a scale of 0 to 1. "
                "0 = completely different meaning. 1 = identical meaning. "
                "Respond with only a number like 0.85."
            ),
            user_message=f"Text A: {output}\n\nText B: {expected}",
            temperature=0.0,
            max_tokens=10,
        )
        try:
            return float(response.content.strip()) / 1.0
        except ValueError:
            # Fall back to token overlap
            a = set(output.lower().split())
            b = set(expected.lower().split())
            if not a or not b:
                return 1.0 if a == b else 0.0
            return len(a & b) / len(a | b)

    def evaluate_tier(self, individual: Individual, task: Task,
                      tier: int, metric: Metric,
                      metric_fn: Callable | None = None) -> float:
        """Evaluate an individual on a specific tier's test cases.

        Returns fitness score (0.0 to 1.0).
        Also updates individual.eval_count and individual.fitness_tier.
        """
        if not task.test_cases:
            return 1.0

        outputs = []
        for tc in task.test_cases:
            output = self._run_prompt(individual.prompt, tc.input)
            outputs.append(output)

        score = self._score_outputs(
            outputs,
            [tc.expected for tc in task.test_cases],
            metric,
            metric_fn,
        )

        individual.eval_count += len(task.test_cases)
        individual.fitness_tier = max(individual.fitness_tier, tier)
        individual.fitness = score
        return score

    def progressive_evaluate(
        self,
        individual: Individual,
        tier1: Task,
        tier2: Task,
        tier3: Task,
        metric: Metric,
        metric_fn: Callable | None = None,
        tier1_threshold: float = 0.3,
        tier2_threshold: float = 0.5,
    ) -> float:
        """Three-tier progressive evaluation.

        Returns early (prunes) if the individual fails to meet the threshold
        at tier 1 or tier 2, saving tokens on unpromising candidates.

        Returns the final fitness score (from the highest tier reached).
        """
        # Tier 1 — quick screen
        score = self.evaluate_tier(individual, tier1, 1, metric, metric_fn)
        if score < tier1_threshold:
            return score  # Pruned at tier 1

        # Tier 2 — better estimate
        score = self.evaluate_tier(individual, tier2, 2, metric, metric_fn)
        if score < tier2_threshold:
            return score  # Pruned at tier 2

        # Tier 3 — full evaluation (only for top candidates)
        score = self.evaluate_tier(individual, tier3, 3, metric, metric_fn)
        return score

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def cache_stats(self) -> dict:
        """Return cache statistics."""
        return {
            "size": len(self._cache),
            "estimated_tokens_saved": len(self._cache) * 512,
        }
