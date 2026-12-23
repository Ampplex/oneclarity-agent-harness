from __future__ import annotations
from dataclasses import dataclass
from app.models.base import TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


# USD per 1,000,000 tokens (update exact rates when your benchmark model is finalized)
MODEL_PRICING: dict[str, ModelPricing] = {
    "mock-v1": ModelPricing(input_per_m=1.00, cached_input_per_m=0.25, output_per_m=4.00),
    "gpt-4.1-mini": ModelPricing(input_per_m=0.40, cached_input_per_m=0.10, output_per_m=1.60),
    "gpt-4.1": ModelPricing(input_per_m=2.00, cached_input_per_m=0.50, output_per_m=8.00),
    "claude-sonnet-4-5": ModelPricing(input_per_m=3.00, cached_input_per_m=0.30, output_per_m=15.00),
    "claude-haiku-4-5": ModelPricing(input_per_m=1.00, cached_input_per_m=0.10, output_per_m=5.00),
}

DEFAULT_PRICING = ModelPricing(input_per_m=2.00, cached_input_per_m=0.50, output_per_m=8.00)


def resolve_pricing(model: str) -> ModelPricing:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    lowered = model.lower()
    # Match cross-region / dated Bedrock IDs such as us.anthropic.claude-haiku-4-5-20251001-v1:0
    for key, pricing in MODEL_PRICING.items():
        if key in lowered:
            return pricing
    return DEFAULT_PRICING


def compute_cost_usd(model: str, usage: TokenUsage) -> float:
    pricing = resolve_pricing(model)
    # Treat input_tokens as uncached input tokens; cached_tokens billed at cached rate
    return (
        (usage.input_tokens * pricing.input_per_m)
        + (usage.cached_tokens * pricing.cached_input_per_m)
        + (usage.output_tokens * pricing.output_per_m)
    ) / 1_000_000.0
