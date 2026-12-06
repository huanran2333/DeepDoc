"""Budget selection follows the trusted selected Skill and provider capability."""

import pytest

from app.agent import factory
from app.agent.reasoning_budget import budget_extra_body, reasoning_budget


@pytest.mark.parametrize(("skill", "expected"), [
    (None, 1024),
    ("information-extraction", 512),
    ("document-comparison", 1536),
    ("comprehensive-analysis", 1536),
])
def test_trusted_skill_sets_each_model_call_budget(skill, expected, monkeypatch):
    settings = factory.get_settings().model_copy(update={
        "chat_model": "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4",
        "chat_backup_model": "Qwen3.8-27B-AWQ-INT4",
    })
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    model = factory.create_chat_model(selected_skill=skill)
    assert reasoning_budget(skill) == expected
    assert model.extra_body == {"thinking_token_budget": expected}
    assert model._backup.extra_body is None


def test_unsupported_model_does_not_receive_provider_specific_budget(monkeypatch):
    settings = factory.get_settings().model_copy(update={
        "chat_model": "unverified-model", "chat_backup_model": None,
    })
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    assert budget_extra_body(settings.chat_model, "document-comparison") == {}
    assert factory.create_chat_model(selected_skill="document-comparison").extra_body is None


def test_unknown_skill_uses_default_without_result_kind_routing():
    assert reasoning_budget("future-skill") == 1024
