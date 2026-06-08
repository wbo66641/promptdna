"""Genetic engine — main evolution loop for prompt optimization."""

from __future__ import annotations

import random
import time
from typing import Callable

from promptdna.types import (
    EngineConfig, EvolutionResult, GenerationStats,
    Individual, Task, Metric,
)
from promptdna.llm import LLMAdapter
from promptdna.evaluator import Evaluator
from promptdna.operators import OperatorFactory


class PromptDNA:
    """Token-efficient evolutionary prompt optimizer.

    Usage:
        from promptdna import PromptDNA, Task, TestCase

        task = Task(
            name="sentiment",
            description="Classify customer sentiment as positive/negative/neutral.",
            test_cases=[TestCase(input="...", expected="..."), ...],
        )

        optimizer = PromptDNA(api_key="sk-...", model="deepseek-chat")
        result = optimizer.optimize(task)
        print(result.best_prompt)
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        base_url: str | None = None,
        config: EngineConfig | None = None,
        llm: LLMAdapter | None = None,  # For testing with mock LLM
    ):
        self.config = config or EngineConfig()
        if llm is not None:
            self.llm = llm
        else:
            from promptdna.llm import OpenAIAdapter
            self.llm = OpenAIAdapter(model=model, api_key=api_key, base_url=base_url)

        self.evaluator: Evaluator | None = None
        self.operators: OperatorFactory | None = None
        self._history: list[GenerationStats] = []
        self._best_individual: Individual | None = None

    def optimize(
        self,
        task: Task,
        seed_prompt: str | None = None,
        progress_callback: Callable[[GenerationStats], None] | None = None,
    ) -> EvolutionResult:
        """Run the full evolutionary optimization.

        Args:
            task: The optimization task (description + test cases).
            seed_prompt: Optional initial prompt. If None, generates from task description.
            progress_callback: Optional callback called after each generation.

        Returns:
            EvolutionResult with best prompt, fitness, history, and stats.
        """
        self.evaluator = Evaluator(self.llm)
        self.operators = OperatorFactory(self.llm)
        self._history = []
        self._best_individual = None
        self.llm.reset_token_counter()

        # Split test cases into three tiers
        tier1, tier2, tier3 = task.split(self.config.tier_ratios)

        # Initialize population
        population = self._initialize_population(task, seed_prompt)

        # Evaluate initial population (progressive, all tiers)
        for ind in population:
            score = self.evaluator.progressive_evaluate(
                ind, tier1, tier2, tier3, task.metric, task.metric_fn,
            )
            ind.fitness = score
            self._update_best(ind)

        plateau_counter = 0
        best_overall = self._best_individual.fitness if self._best_individual else 0.0

        for gen in range(self.config.max_generations):
            gen_start_best = best_overall

            # Sort by fitness
            population.sort(key=lambda x: x.fitness or 0.0, reverse=True)

            # Record stats
            stats = self._record_stats(gen, population)
            self._history.append(stats)
            if progress_callback:
                progress_callback(stats)

            # Check convergence
            if self._best_individual and self._best_individual.fitness is not None:
                if self._best_individual.fitness >= self.config.convergence_threshold:
                    return self._build_result("threshold_reached")

            # Check plateau
            if self._best_individual and self._best_individual.fitness is not None:
                if abs((self._best_individual.fitness or 0) - best_overall) < 0.001:
                    plateau_counter += 1
                else:
                    plateau_counter = 0
                best_overall = self._best_individual.fitness

            if plateau_counter >= self.config.early_stop_patience:
                return self._build_result("plateau")

            # Check token budget
            if self.llm.total_tokens >= self.config.token_budget:
                return self._build_result("budget_exceeded")

            # Build next generation
            population = self._evolve_generation(population, task)

            # Evaluate new individuals (only unevaluated ones)
            for ind in population:
                if ind.fitness is None:
                    score = self.evaluator.progressive_evaluate(
                        ind, tier1, tier2, tier3, task.metric, task.metric_fn,
                    )
                    ind.fitness = score
                    self._update_best(ind)

        return self._build_result("max_generations")

    # ── Internal methods ──────────────────────────────────────────

    def _initialize_population(self, task: Task, seed_prompt: str | None) -> list[Individual]:
        """Create the initial population."""
        population = []

        # Generate seed prompts
        if seed_prompt:
            seeds = [seed_prompt]
            # Create variants via mutation
            for _ in range(self.config.population_size - 1):
                variants = self.operators.generate_seed_variants(task.description, count=3)
                seeds.extend(variants)
            seeds = seeds[:self.config.population_size]
        else:
            seeds = self.operators.generate_seed_variants(
                task.description, count=self.config.population_size
            )

        for i, prompt in enumerate(seeds):
            ind = Individual(prompt=prompt, generation=0, origin="seed")
            population.append(ind)

        return population[:self.config.population_size]

    def _evolve_generation(self, population: list[Individual], task: Task) -> list[Individual]:
        """Apply selection, crossover, mutation to produce next generation."""
        population.sort(key=lambda x: x.fitness or 0.0, reverse=True)
        gen = population[0].generation + 1 if population else 1

        # Elitism: keep top N
        elites = population[:self.config.elite_count]
        new_pop = [Individual(prompt=e.prompt, generation=gen, origin="elite",
                              parent_ids=[e.id]) for e in elites]

        non_elites = population[self.config.elite_count:]

        # Crossover
        num_crossover = int(len(non_elites) * self.config.crossover_rate)
        for _ in range(num_crossover):
            parents = random.sample(population, k=min(2, len(population)))
            if len(parents) == 2:
                child_prompt = self.operators.crossover(parents[0].prompt, parents[1].prompt)
                child = Individual(
                    prompt=child_prompt, generation=gen,
                    origin="crossover",
                    parent_ids=[p.id for p in parents],
                )
                new_pop.append(child)

        # Mutation
        num_mutate = int(len(non_elites) * self.config.mutation_rate)
        remaining = [p for p in non_elites if p.id not in {c.parent_ids[0] for c in new_pop if c.origin == "crossover"}]
        for _ in range(num_mutate):
            if remaining:
                parent = random.choice(remaining)
                mutated_prompt = self.operators.mutate(parent.prompt)
                child = Individual(
                    prompt=mutated_prompt, generation=gen,
                    origin="mutation", parent_ids=[parent.id],
                )
                new_pop.append(child)

        # Random new blood (diversity)
        for _ in range(self.config.random_new_per_gen):
            new_prompt = self.operators.generate_seed(task.description)
            new_pop.append(Individual(prompt=new_prompt, generation=gen, origin="random_new"))

        # Fill up to population size with copies of best performers (with mutation)
        while len(new_pop) < self.config.population_size:
            base = random.choice(population[:self.config.elite_count])
            mutated = self.operators.mutate(base.prompt)
            new_pop.append(Individual(
                prompt=mutated, generation=gen,
                origin="mutation", parent_ids=[base.id],
            ))

        return new_pop[:self.config.population_size]

    def _update_best(self, individual: Individual):
        """Track the best individual seen so far."""
        if individual.fitness is None:
            return
        if (self._best_individual is None or
                self._best_individual.fitness is None or
                individual.fitness > self._best_individual.fitness):
            self._best_individual = individual

    def _record_stats(self, gen: int, population: list[Individual]) -> GenerationStats:
        """Compute statistics for the current generation."""
        fitnesses = [p.fitness for p in population if p.fitness is not None]
        if not fitnesses:
            fitnesses = [0.0]

        elites = sum(1 for p in population if p.origin == "elite")
        crossovers = sum(1 for p in population if p.origin == "crossover")
        mutations = sum(1 for p in population if p.origin == "mutation")

        return GenerationStats(
            generation=gen,
            population_size=len(population),
            best_fitness=max(fitnesses),
            mean_fitness=sum(fitnesses) / len(fitnesses),
            median_fitness=sorted(fitnesses)[len(fitnesses) // 2],
            worst_fitness=min(fitnesses),
            tokens_used_this_gen=0,  # Approximate
            tokens_used_total=self.llm.total_tokens,
            elite_count=elites,
            new_from_crossover=crossovers,
            new_from_mutation=mutations,
        )

    def _build_result(self, reason: str) -> EvolutionResult:
        """Build the final EvolutionResult."""
        if self._best_individual is None:
            raise RuntimeError("No best individual found — population was empty?")

        return EvolutionResult(
            best_prompt=self._best_individual.prompt,
            best_fitness=self._best_individual.fitness or 0.0,
            best_individual=self._best_individual,
            history=self._history,
            total_tokens=self.llm.total_tokens,
            total_generations=len(self._history),
            converged=reason in ("threshold_reached", "plateau"),
            convergence_reason=reason,
        )
