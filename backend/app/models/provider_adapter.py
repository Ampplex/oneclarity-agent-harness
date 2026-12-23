from __future__ import annotations
from app.models.anthropic_provider import AnthropicProvider
from app.models.base import BaseModelProvider
from app.models.bedrock_provider import BedrockProvider
from app.models.mock_provider import ScriptedMockProvider, csv_bugfix_script
from app.models.openai_provider import OpenAIProvider


def create_provider(provider_name: str, **kwargs) -> BaseModelProvider:
    name = provider_name.strip().lower()
    if name == "openai":
        return OpenAIProvider(**kwargs)
    if name == "anthropic":
        return AnthropicProvider(**kwargs)
    if name == "bedrock":
        return BedrockProvider(**kwargs)
    if name == "mock":
        return ScriptedMockProvider(kwargs.get("script") or csv_bugfix_script())
    raise ValueError(f"Unsupported provider '{provider_name}'. Expected openai, anthropic, bedrock, or mock.")
