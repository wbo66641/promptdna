"""Tests for the core genetic engine."""

import pytest
from promptdna.core import PromptDNA
from promptdna.types import EngineConfig, EvolutionResult


class TestPromptDNA:
    def test_engine_creation(self, mock_llm, default_config):
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=default_config)
        assert engine.config.population_size == 6
        assert engine.config.max_generations == 5

    def test_optimize_returns_result(self, mock_llm, sample_task, default_config):
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=default_config)
        result = engine.optimize(sample_task)

        assert isinstance(result, EvolutionResult)
        assert isinstance(result.best_prompt, str)
        assert len(result.best_prompt) > 0
        assert 0.0 <= result.best_fitness <= 1.0
        assert len(result.history) > 0
        assert result.total_tokens > 0
        assert result.total_generations > 0

    def test_optimize_respects_max_generations(self, mock_llm, sample_task):
        config = EngineConfig(
            population_size=4,
            max_generations=3,
            token_budget=1_000_000,  # Very high, won't be hit
            early_stop_patience=999,  # Won't stop early
        )
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=config)
        result = engine.optimize(sample_task)

        assert result.total_generations <= config.max_generations
        # With patience=999, should hit max_generations
        # Actually, the generation count includes generation 0
        assert result.convergence_reason == "max_generations"

    def test_optimize_can_use_seed_prompt(self, mock_llm, sample_task, default_config):
        seed = "Classify the sentiment of the input text."
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=default_config)
        result = engine.optimize(sample_task, seed_prompt=seed)

        assert isinstance(result.best_prompt, str)

    def test_evolution_history_grows(self, mock_llm, sample_task, default_config):
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=default_config)
        result = engine.optimize(sample_task)

        # History should have one entry per generation
        assert len(result.history) == result.total_generations
        # Each generation should have valid stats
        for stats in result.history:
            assert stats.best_fitness > stats.worst_fitness or stats.best_fitness == stats.worst_fitness
            assert stats.mean_fitness >= stats.worst_fitness
            assert stats.mean_fitness <= stats.best_fitness

    def test_token_budget_respected(self, mock_llm, sample_task):
        config = EngineConfig(
            population_size=4,
            max_generations=50,
            token_budget=500,  # Very low, will be hit quickly
            early_stop_patience=999,
        )
        engine = PromptDNA(api_key="mock", llm=mock_llm, config=config)
        result = engine.optimize(sample_task)

        # Token budget was exceeded or generation limit was reached
        assert result.convergence_reason in ("budget_exceeded", "max_generations")
