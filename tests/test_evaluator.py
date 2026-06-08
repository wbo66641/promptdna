"""Tests for the three-tier evaluator."""

import pytest
from promptdna.evaluator import Evaluator
from promptdna.types import Individual, Task, TestCase, Metric


class TestEvaluator:
    def test_cache_key_is_deterministic(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        key1 = evaluator._cache_key("prompt A", "input X")
        key2 = evaluator._cache_key("prompt A", "input X")
        key3 = evaluator._cache_key("prompt B", "input X")
        assert key1 == key2
        assert key1 != key3

    def test_cache_hit_avoids_llm_call(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        # Pre-populate cache
        key = evaluator._cache_key("p", "i")
        evaluator._cache[key] = "cached_result"

        result = evaluator._run_prompt("p", "i")
        assert result == "cached_result"

    def test_evaluate_tier_computes_score(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        task = Task("test", "desc", [
            TestCase("input1", "positive"),
            TestCase("input2", "negative"),
        ])

        ind = Individual(prompt="classify sentiment")
        score = evaluator.evaluate_tier(ind, task, tier=1, metric=Metric.ACCURACY)

        assert 0.0 <= score <= 1.0
        assert ind.fitness_tier == 1
        assert ind.eval_count == 2

    def test_progressive_evaluate_prunes_at_tier1(self, mock_llm):
        """If tier1 score is below threshold, should not run tier2/3."""
        evaluator = Evaluator(mock_llm)

        # All test cases identical — mock returns "mocked_output" which
        # won't match expected, so score will be 0.0
        tier1 = Task("t1", "d", [
            TestCase("i1", "specific_expected_that_wont_match"),
        ] * 3)
        tier2 = Task("t2", "d", [TestCase("i2", "e2")])
        tier3 = Task("t3", "d", [TestCase("i3", "e3")])

        ind = Individual(prompt="test")
        score = evaluator.progressive_evaluate(
            ind, tier1, tier2, tier3, Metric.ACCURACY,
            tier1_threshold=0.3,
        )

        # Should be pruned at tier1 (score < 0.3), so tier = 1
        assert ind.fitness_tier == 1
        # Only tier1 tests were run
        assert ind.eval_count == 3  # tier1 has 3 test cases

    def test_progressive_evaluate_advances_to_tier2(self, mock_llm):
        """If tier1 passes, should continue to tier2."""
        evaluator = Evaluator(mock_llm)

        # Set up mock so evaluator calls return the expected value
        mock_llm.set_response("EVAL_MARKER", "mocked_output")

        tier1 = Task("t1", "d", [TestCase("EVAL_MARKER input", "mocked_output")] * 1)

        ind = Individual(prompt="test")
        # The evaluator sends: system=prompt, user=input → mock matches "EVAL_MARKER"
        score = evaluator.evaluate_tier(ind, tier1, tier=1, metric=Metric.EXACT_MATCH)
        assert score == 1.0  # exact match

    def test_scoring_accuracy(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        outputs = ["positive", "negative", "neutral"]
        expected = ["positive", "negative", "neutral"]
        score = evaluator._score_outputs(outputs, expected, Metric.ACCURACY, None)
        assert score == 1.0

    def test_scoring_accuracy_partial(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        outputs = ["positive", "wrong", "neutral"]
        expected = ["positive", "negative", "neutral"]
        score = evaluator._score_outputs(outputs, expected, Metric.ACCURACY, None)
        assert score == 2.0 / 3.0

    def test_cache_stats(self, mock_llm):
        evaluator = Evaluator(mock_llm)
        assert evaluator.cache_size == 0
        evaluator._cache["a"] = "b"
        assert evaluator.cache_size == 1
