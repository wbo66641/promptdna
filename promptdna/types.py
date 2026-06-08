"""Core data types for PromptDNA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
import uuid


class Metric(Enum):
    ACCURACY = "accuracy"
    F1 = "f1"
    EXACT_MATCH = "exact_match"
    SEMANTIC_SIMILARITY = "semantic_similarity"
    CUSTOM = "custom"


@dataclass
class TestCase:
    """A single input/expected-output pair for evaluating prompts."""
    input: str
    expected: str
    metadata: dict = field(default_factory=dict)


TestCase.__test__ = False  # Suppress pytest collection warning


@dataclass
class Task:
    """Definition of the optimization target."""
    name: str
    description: str
    test_cases: list[TestCase]
    metric: Metric = Metric.ACCURACY
    metric_fn: Callable | None = None  # For Metric.CUSTOM

    @property
    def size(self) -> int:
        return len(self.test_cases)

    def split(self, ratios: tuple[float, float, float]) -> tuple["Task", "Task", "Task"]:
        """Split test cases into three tiers. Ratios sum to 1.0."""
        assert abs(sum(ratios) - 1.0) < 0.001
        cases = self.test_cases.copy()
        n = len(cases)
        i = int(n * ratios[0])
        j = i + int(n * ratios[1])
        tier1 = Task(f"{self.name}-t1", self.description, cases[:i], self.metric, self.metric_fn)
        tier2 = Task(f"{self.name}-t2", self.description, cases[i:j], self.metric, self.metric_fn)
        tier3 = Task(f"{self.name}-t3", self.description, cases[j:], self.metric, self.metric_fn)
        return tier1, tier2, tier3


@dataclass
class Individual:
    """A single prompt candidate in the population."""
    prompt: str
    fitness: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    origin: str = "seed"  # seed, crossover, mutation
    fitness_tier: int = 0  # Which tier was used (1-3)
    eval_count: int = 0     # Number of test cases actually evaluated


@dataclass
class GenerationStats:
    """Statistics for one generation."""
    generation: int
    population_size: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    worst_fitness: float
    tokens_used_this_gen: int
    tokens_used_total: int
    elite_count: int
    new_from_crossover: int
    new_from_mutation: int


@dataclass
class EvolutionResult:
    """Complete result of an optimization run."""
    best_prompt: str
    best_fitness: float
    best_individual: Individual
    history: list[GenerationStats]
    total_tokens: int
    total_generations: int
    converged: bool
    convergence_reason: str = ""  # "max_generations", "plateau", "budget_exceeded", "threshold_reached"


@dataclass
class EngineConfig:
    """Configuration for the genetic engine."""
    population_size: int = 10
    max_generations: int = 20
    token_budget: int = 200_000
    elite_count: int = 2
    tournament_size: int = 3
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    random_new_per_gen: int = 1  # Number of random new prompts per generation (diversity)
    early_stop_patience: int = 5  # Stop if no improvement for N generations
    convergence_threshold: float = 0.98  # Stop if best fitness >= this
    tier_ratios: tuple[float, float, float] = (0.2, 0.3, 0.5)  # Tier 1/2/3 split ratios
