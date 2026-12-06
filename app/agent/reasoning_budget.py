"""Per-call reasoning budgets for the verified local chat model."""

from typing import Final


REASONING_BUDGETS: Final = {
    None: 1024,
    "information-extraction": 512,
    "document-comparison": 1536,
    "comprehensive-analysis": 1536,
}

# The primary model was verified against the local OpenAI-compatible endpoint.
# The configured backup ignored this parameter during the same probe.
SUPPORTED_BUDGET_MODELS: Final = frozenset({
    "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4",
})


def reasoning_budget(selected_skill: str | None) -> int:
    """Use only the trusted Run skill, never a benchmark category or result kind."""
    return REASONING_BUDGETS.get(selected_skill, REASONING_BUDGETS[None])


def budget_extra_body(model_name: str | None, selected_skill: str | None) -> dict:
    """Send the vLLM sampling parameter only to a model verified to honor it."""
    if model_name not in SUPPORTED_BUDGET_MODELS:
        return {}
    return {"thinking_token_budget": reasoning_budget(selected_skill)}
