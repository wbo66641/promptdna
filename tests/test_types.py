"""Tests for core data types."""

from promptdna.types import Task, TestCase, Metric, Individual, EngineConfig


class TestTask:
    def test_task_creation(self, sample_task):
        assert sample_task.name == "sentiment-analysis"
        assert sample_task.size == 10
        assert sample_task.metric == Metric.ACCURACY

    def test_task_split(self, sample_task):
        t1, t2, t3 = sample_task.split((0.2, 0.3, 0.5))

        assert t1.size == 2  # 20% of 10
        assert t2.size == 3  # 30% of 10
        assert t3.size == 5  # 50% of 10

        # Total should equal original
        assert t1.size + t2.size + t3.size == sample_task.size

    def test_task_split_small(self):
        task = Task("test", "desc", [TestCase("a", "b")] * 3, Metric.ACCURACY)
        t1, t2, t3 = task.split((0.33, 0.33, 0.34))
        assert t1.size + t2.size + t3.size == 3

    def test_test_case_defaults(self):
        tc = TestCase(input="hello", expected="hi")
        assert tc.input == "hello"
        assert tc.expected == "hi"
        assert tc.metadata == {}


class TestIndividual:
    def test_individual_creation(self):
        ind = Individual(prompt="test prompt")
        assert ind.prompt == "test prompt"
        assert ind.fitness is None
        assert len(ind.id) == 8
        assert ind.generation == 0

    def test_individual_with_fitness(self):
        ind = Individual(prompt="test", fitness=0.85)
        assert ind.fitness == 0.85

    def test_individual_unique_ids(self):
        ids = {Individual(prompt="p").id for _ in range(100)}
        assert len(ids) == 100  # All unique


class TestEngineConfig:
    def test_defaults(self):
        config = EngineConfig()
        assert config.population_size == 10
        assert config.max_generations == 20
        assert config.token_budget == 200_000
        assert config.elite_count == 2
        assert config.mutation_rate == 0.3

    def test_custom_config(self):
        config = EngineConfig(population_size=5, max_generations=10)
        assert config.population_size == 5
        assert config.max_generations == 10
