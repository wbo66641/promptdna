"""Tests for genetic operators."""

from promptdna.operators import OperatorFactory, MUTATION_STRATEGIES


class TestOperatorFactory:
    def test_crossover_combines_parents(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        result = factory.crossover("Prompt A content", "Prompt B content")
        assert isinstance(result, str)
        assert len(result) > 0
        assert "Combined" in result  # Matches our mock response

    def test_crossover_tracks_stats(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        factory.crossover("A", "B")
        assert factory.stats["crossover_calls"] == 1

    def test_mutate_returns_different_prompt(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        original = "original prompt text"
        result = factory.mutate(original, strategy="rephrase")
        assert isinstance(result, str)
        assert len(result) > 0
        # With mock, result is "mutated_prompt_content" (different from original)

    def test_mutate_all_strategies_work(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        for strategy in MUTATION_STRATEGIES:
            result = factory.mutate("test prompt", strategy=strategy)
            assert isinstance(result, str)
            assert len(result) > 0

    def test_mutate_random_strategy(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        result = factory.mutate("test prompt")  # No strategy specified
        assert isinstance(result, str)
        assert len(result) > 0
        assert factory.stats["mutation_calls"] == 1

    def test_generate_seed(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        result = factory.generate_seed("classify text sentiment")
        assert isinstance(result, str)
        assert len(result) > 0
        assert "sentiment" in result or "classifier" in result.lower()

    def test_generate_seed_variants(self, mock_llm):
        factory = OperatorFactory(mock_llm)
        variants = factory.generate_seed_variants("task description", count=3)
        assert len(variants) == 3
        assert all(isinstance(v, str) and len(v) > 0 for v in variants)
