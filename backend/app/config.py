from __future__ import annotations
import os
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
    if "mistral-large-3" in lowered or "mistral-large3" in lowered:
        input_per_m = float(
            os.environ.get(
                "MISTRAL_LARGE_3_INPUT_PER_M",
                "0.50",
            )
        )
        cached_input_per_m = float(
            os.environ.get(
                "MISTRAL_LARGE_3_CACHED_INPUT_PER_M",
                str(input_per_m),
            )
        )
        output_per_m = float(
            os.environ.get(
                "MISTRAL_LARGE_3_OUTPUT_PER_M",
                "1.50",
            )
        )
        return ModelPricing(
            input_per_m=input_per_m,
            cached_input_per_m=cached_input_per_m,
            output_per_m=output_per_m,
        )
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


def estimate_max_cost_usd(model: str, max_steps: int, max_cost_usd: float) -> dict[str, float]:
    """Estimate worst-case run cost assuming typical context growth and compare against user cap."""
    pricing = resolve_pricing(model)
    # Conservative heuristic: ~1.5k uncached + ~6k cached + ~400 output tokens per step
    per_step = (
        (1_500 * pricing.input_per_m)
        + (6_000 * pricing.cached_input_per_m)
        + (400 * pricing.output_per_m)
    ) / 1_000_000.0
    projected = round(per_step * max_steps, 4)
    return {
        "estimated_step_cost_usd": round(per_step, 5),
        "projected_steps_cost_usd": projected,
        "effective_max_cost_usd": round(min(projected, max_cost_usd) if max_cost_usd > 0 else projected, 4),
        "hard_cap_usd": round(max_cost_usd, 4),
    }
