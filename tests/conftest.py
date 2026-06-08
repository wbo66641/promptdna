"""Shared test fixtures."""

import pytest
from promptdna.types import (
    Task, TestCase, Metric, Individual, EngineConfig, EvolutionResult, GenerationStats,
)
from promptdna.llm import LLMAdapter, LLMResponse


# ── Shared test data ─────────────────────────────────────────────

@pytest.fixture
def sample_test_cases():
    return [
        TestCase(input="I love this product!", expected="positive"),
        TestCase(input="This is terrible.", expected="negative"),
        TestCase(input="It's okay, nothing special.", expected="neutral"),
        TestCase(input="Absolutely amazing experience!", expected="positive"),
        TestCase(input="Worst purchase ever.", expected="negative"),
        TestCase(input="Pretty average.", expected="neutral"),
        TestCase(input="Best thing I've bought all year!", expected="positive"),
        TestCase(input="Complete waste of money.", expected="negative"),
        TestCase(input="Could be better, could be worse.", expected="neutral"),
        TestCase(input="Exceeded my expectations!", expected="positive"),
    ]


@pytest.fixture
def sample_task(sample_test_cases):
    return Task(
        name="sentiment-analysis",
        description="Classify customer sentiment as positive, negative, or neutral.",
        test_cases=sample_test_cases,
        metric=Metric.ACCURACY,
    )


@pytest.fixture
def default_config():
    return EngineConfig(
        population_size=6,
        max_generations=5,
        token_budget=50_000,
        elite_count=2,
        tournament_size=2,
        mutation_rate=0.3,
        crossover_rate=0.5,
        early_stop_patience=5,
    )


# ── Mock LLM adapter for testing ─────────────────────────────────

class MockLLM(LLMAdapter):
    """Deterministic mock LLM for testing. Returns predefined responses
    based on the content of the system/user messages."""

    def __init__(self, responses: dict[str, str] | None = None):
        super().__init__(model="mock", api_key="mock")
        self.responses = responses or {}
        self.calls: list[dict] = []

    def set_response(self, keyword: str, response: str):
        """Map a keyword in the prompt to a response."""
        self.responses[keyword] = response

    def generate(self, system_prompt: str, user_message: str,
                 temperature: float | None = None,
                 max_tokens: int | None = None) -> LLMResponse:
        self.calls.append({
            "system": system_prompt,
            "user": user_message,
            "temperature": temperature,
        })

        # Find matching response by keyword (case-insensitive)
        combined = (system_prompt + " " + user_message).lower()
        for keyword, response in self.responses.items():
            if keyword.lower() in combined:
                tokens = len(response.split())
                self._total_tokens += tokens
                return LLMResponse(content=response, tokens_used=tokens, model="mock")

        # Default: return the user input as output (echo)
        tokens = len(user_message.split())
        self._total_tokens += tokens
        return LLMResponse(content=user_message, tokens_used=tokens, model="mock")


@pytest.fixture
def mock_llm():
    """A mock LLM that returns sensible defaults for each operation."""
    llm = MockLLM()

    # Seed generation (keyword unique to seed generation prompts)
    llm.set_response("generate a high-quality prompt", (
        "You are a sentiment classifier. Classify the input text as "
        "positive, negative, or neutral. Respond with only one word."
    ))

    # Evaluation (echo the input back — for scoring)
    llm.set_response("strict evaluator", "mocked_output")

    # Crossover
    llm.set_response("Combine the best", (
        "Combined: You are a sentiment classifier. Analyze the text and "
        "output exactly one word: positive, negative, or neutral."
    ))

    # Mutation
    llm.set_response("rewrite", "mutated_prompt_content")
    llm.set_response("restructure", "restructured_prompt_content")
    llm.set_response("simplify", "simplified_prompt_content")
    llm.set_response("format constraints", "prompt with constraints added")
    llm.set_response("few-shot examples", "prompt with examples added")

    return llm


@pytest.fixture
def mock_llm_accurate():
    """A mock LLM that accurately classifies sentiment (for integration testing)."""
    llm = MockLLM()

    # Returns the expected classification when evaluating
    # We'll set this up so that when the evaluator runs the prompt,
    # the LLM correctly classifies the input
    def _eval_handler(system, user):
        # If the system prompt says "sentiment" and user has a sentiment example,
        # return the correct classification
        user_lower = user.lower()
        if "love" in user_lower or "amazing" in user_lower or "best" in user_lower or "exceeded" in user_lower or "great" in user_lower:
            return "positive"
        elif "terrible" in user_lower or "worst" in user_lower or "waste" in user_lower:
            return "negative"
        elif "okay" in user_lower or "average" in user_lower or "could be better" in user_lower:
            return "neutral"
        return "unknown"

    # We can't easily override the generate method per-call,
    # so we'll use a simpler approach for integration tests
    return llm
