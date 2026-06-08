"""LLM adapter — unified interface for DeepSeek, Claude, OpenAI."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json


@dataclass
class LLMResponse:
    content: str
    tokens_used: int
    model: str


class LLMAdapter(ABC):
    """Abstract base for LLM provider adapters."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None,
                 temperature: float = 0.7, max_tokens: int = 2048):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._total_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @abstractmethod
    def generate(self, system_prompt: str, user_message: str,
                 temperature: float | None = None,
                 max_tokens: int | None = None) -> LLMResponse:
        """Send a request and return the response."""
        ...

    def reset_token_counter(self):
        self._total_tokens = 0


class OpenAIAdapter(LLMAdapter):
    """Adapter for OpenAI-compatible APIs (DeepSeek, OpenAI, Groq, etc.)."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None, **kwargs):
        super().__init__(model, api_key, base_url, **kwargs)

    def _get_client(self):
        from openai import OpenAI
        return OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(self, system_prompt: str, user_message: str,
                 temperature: float | None = None,
                 max_tokens: int | None = None) -> LLMResponse:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )
        tokens = response.usage.total_tokens if response.usage else 0
        self._total_tokens += tokens
        content = response.choices[0].message.content or ""
        return LLMResponse(content=content, tokens_used=tokens, model=self.model)

    def generate_json(self, system_prompt: str, user_message: str,
                      temperature: float | None = None,
                      max_tokens: int | None = None) -> dict:
        """Generate and parse JSON response."""
        response = self.generate(
            system_prompt=system_prompt,
            user_message=user_message + "\n\nRespond with JSON only.",
            temperature=temperature if temperature is not None else 0.3,
            max_tokens=max_tokens,
        )
        content = response.content.strip()
        # Strip markdown code fences if present
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        try:
            return json.loads(content.strip())
        except json.JSONDecodeError:
            # Try to extract JSON from the text
            import re
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError(f"Failed to parse JSON from response: {content[:200]}")


# Shortcut factory for DeepSeek
def create_deepseek_adapter(api_key: str, model: str = "deepseek-chat",
                            base_url: str = "https://api.deepseek.com/v1",
                            **kwargs) -> OpenAIAdapter:
    return OpenAIAdapter(model=model, api_key=api_key, base_url=base_url, **kwargs)
