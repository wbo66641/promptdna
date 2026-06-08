"""Genetic operators — LLM-driven crossover and mutation for prompt evolution."""

import random
from promptdna.llm import LLMAdapter

# ── Crossover prompts ─────────────────────────────────────────────

CROSSOVER_SYSTEM = """You are an expert prompt engineer. Your task is to combine the best
elements of two prompts into a single, more effective prompt.

Rules:
1. Preserve the core instruction structure
2. Take the clearest phrasing from each parent
3. Adopt the better formatting (bullet points, sections, etc.)
4. Keep the stronger constraints and examples
5. Remove redundancies — don't repeat things both parents say
6. Output ONLY the combined prompt, no explanation."""

CROSSOVER_USER = """Parent A:
---
{prompt_a}
---

Parent B:
---
{prompt_b}
---

Combined prompt (better than both parents):"""

# ── Mutation strategies ───────────────────────────────────────────

MUTATION_STRATEGIES = {
    "rephrase": {
        "description": "Rewrite the prompt in a completely different style while preserving the core instruction.",
        "system": """You are an expert prompt engineer. Rewrite the given prompt in a
different style to make it more effective. Options: more concise, more detailed,
more authoritative, more conversational. Pick whichever style would work best.

Output ONLY the rewritten prompt, no explanation.""",
    },
    "add_constraint": {
        "description": "Add output format constraints (e.g., 'respond in JSON', 'use bullet points').",
        "system": """You are an expert prompt engineer. Improve the given prompt by adding
specific output format constraints. For example: "Respond in JSON format",
"Use bullet points", "Keep answers under 50 words", "Include step-by-step reasoning".

Output ONLY the improved prompt, no explanation.""",
    },
    "add_examples": {
        "description": "Add or improve few-shot examples in the prompt.",
        "system": """You are an expert prompt engineer. Improve the given prompt by adding
or enhancing few-shot examples that illustrate the desired output format and quality.

Output ONLY the improved prompt with examples, no explanation.""",
    },
    "restructure": {
        "description": "Restructure the prompt with clear sections: Role, Task, Format, Constraints, Examples.",
        "system": """You are an expert prompt engineer. Restructure the given prompt into
clear, well-organized sections:
- ROLE: What role should the model play?
- TASK: What exactly needs to be done?
- FORMAT: How should the output be structured?
- CONSTRAINTS: What rules must be followed?
- EXAMPLES: Illustrative input/output pairs (if applicable)

Output ONLY the restructured prompt, no explanation.""",
    },
    "simplify": {
        "description": "Make the prompt shorter and more direct without losing meaning.",
        "system": """You are an expert prompt engineer. Simplify the given prompt to make it
shorter and more direct. Cut unnecessary words, remove redundancy, but preserve
all essential instructions and constraints.

Output ONLY the simplified prompt, no explanation.""",
    },
}

# ── Initial prompt generation ─────────────────────────────────────

SEED_GENERATION_SYSTEM = """You are an expert prompt engineer. Given a task description,
generate a high-quality prompt that will produce excellent results when given to an LLM.

The prompt should:
1. Clearly state what the model should do
2. Specify the output format
3. Include any necessary constraints
4. Be well-structured and easy to follow

Output ONLY the prompt, no explanation."""

SEED_GENERATION_USER = """Task: {task_description}

Generate an effective prompt for this task. The prompt will be used as a system prompt
for an LLM performing this task."""


class OperatorFactory:
    """Factory for LLM-driven genetic operators."""

    def __init__(self, llm: LLMAdapter):
        self.llm = llm
        self._operator_stats = {"crossover_calls": 0, "mutation_calls": 0, "seed_calls": 0}

    def crossover(self, parent_a: str, parent_b: str) -> str:
        """Semantic crossover: combine two prompts into one better prompt."""
        self._operator_stats["crossover_calls"] += 1
        response = self.llm.generate(
            system_prompt=CROSSOVER_SYSTEM,
            user_message=CROSSOVER_USER.format(prompt_a=parent_a, prompt_b=parent_b),
            temperature=0.6,
            max_tokens=1024,
        )
        return response.content.strip()

    def mutate(self, prompt: str, strategy: str | None = None) -> str:
        """Apply a mutation strategy to a prompt.

        Args:
            prompt: The prompt to mutate.
            strategy: Mutation strategy name. If None, picks a random strategy.
        """
        self._operator_stats["mutation_calls"] += 1
        if strategy is None:
            strategy = random.choice(list(MUTATION_STRATEGIES.keys()))

        strategy_def = MUTATION_STRATEGIES[strategy]
        response = self.llm.generate(
            system_prompt=strategy_def["system"],
            user_message=f"Original prompt:\n---\n{prompt}\n---\n\nImproved prompt ({strategy_def['description']}):",
            temperature=0.7,
            max_tokens=1024,
        )
        return response.content.strip()

    def generate_seed(self, task_description: str) -> str:
        """Generate a seed prompt from task description."""
        self._operator_stats["seed_calls"] += 1
        response = self.llm.generate(
            system_prompt=SEED_GENERATION_SYSTEM,
            user_message=SEED_GENERATION_USER.format(task_description=task_description),
            temperature=0.8,
            max_tokens=1024,
        )
        return response.content.strip()

    def generate_seed_variants(self, task_description: str, count: int = 3) -> list[str]:
        """Generate multiple seed variants for initial population diversity."""
        variants = []
        for i in range(count):
            variant = self.generate_seed(task_description)
            # Apply a random mutation to increase diversity
            if i > 0:
                variant = self.mutate(variant, strategy=random.choice(list(MUTATION_STRATEGIES.keys())))
            variants.append(variant)
        return variants

    @property
    def stats(self) -> dict:
        return dict(self._operator_stats)
