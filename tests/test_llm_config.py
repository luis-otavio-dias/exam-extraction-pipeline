from unittest.mock import patch

import pytest

from config import CONFIG, InvalidLLMConfigError, LLMConfig
from processors.enrichment_processor import EnrichmentProcessor
from utils.llm import LLMProviderConfigurationError, load_llm


def test_llm_config_reads_provider_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_request_timeout = 12.5
    expected_enrichment_timeout = 240
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv(
        "LLM_REQUEST_TIMEOUT_SECONDS", str(expected_request_timeout)
    )
    monkeypatch.setenv(
        "ENRICHMENT_TIMEOUT_SECONDS", str(expected_enrichment_timeout)
    )

    config = LLMConfig()

    assert config.provider == "openai_compatible"
    assert config.request_timeout_seconds == expected_request_timeout
    assert config.enrichment_timeout_seconds == expected_enrichment_timeout


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [
        ("MAX_CONCURRENT_REQUESTS", "0"),
        ("LLM_RPM", "0"),
        ("LLM_MAX_RETRIES", "0"),
        ("ENRICHMENT_BATCH_SIZE", "0"),
        ("LLM_REQUEST_TIMEOUT_SECONDS", "0"),
        ("ENRICHMENT_TIMEOUT_SECONDS", "-1"),
        ("LLM_REQUEST_TIMEOUT_SECONDS", "nan"),
        ("ENRICHMENT_TIMEOUT_SECONDS", "inf"),
        ("LLM_RETRY_BASE_DELAY", "-1"),
        ("LLM_RETRY_BASE_DELAY", "inf"),
        ("LLM_TEMPERATURE", "-0.1"),
        ("LLM_TEMPERATURE", "nan"),
    ],
)
def test_llm_config_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, env_name: str, env_value: str
) -> None:
    monkeypatch.setenv(env_name, env_value)

    with pytest.raises(InvalidLLMConfigError):
        LLMConfig()


def test_llm_config_rejects_unknown_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mystery")

    with pytest.raises(InvalidLLMConfigError, match="LLM_PROVIDER"):
        LLMConfig()


def test_explicit_compatible_provider_uses_configured_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    with patch("utils.llm.ChatOpenAI") as client:
        load_llm("model-x", provider="openai_compatible")

    client.assert_called_once_with(
        model="model-x", temperature=0, base_url="https://example.test/v1"
    )


def test_explicit_compatible_provider_requires_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    with pytest.raises(LLMProviderConfigurationError, match="OPENAI_BASE_URL"):
        load_llm("model-x", provider="openai_compatible")


def test_explicit_provider_overrides_model_name_routing() -> None:
    with patch("utils.llm.ChatGoogleGenerativeAI") as client:
        load_llm("arbitrary-model", provider="google")

    client.assert_called_once()


def test_enrichment_processor_disables_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CONFIG.llm, "model_name", "model-x")
    monkeypatch.setattr(CONFIG.llm, "temperature", 0.2)
    with patch("processors.enrichment_processor.load_llm") as factory:
        EnrichmentProcessor()

    factory.assert_called_once_with(
        model_name="model-x", temperature=0.2, max_retries=0
    )


@pytest.mark.parametrize("model_name", ["llama3", "gpt-4o"])
def test_configured_nvidia_provider_overrides_model_routing(
    monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    monkeypatch.setattr(CONFIG.llm, "provider", "nvidia")
    with patch("utils.llm.ChatNVIDIA") as client:
        load_llm(model_name)

    client.assert_called_once()


def test_auto_provider_keeps_azure_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CONFIG.llm, "provider", "auto")
    with patch("utils.llm.load_azure_openai_model") as client:
        load_llm("azure/deployment")

    client.assert_called_once_with("deployment", 0, None)


def test_auto_provider_keeps_google_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CONFIG.llm, "provider", "auto")
    with patch("utils.llm.load_google_generative_ai_model") as client:
        load_llm("gemini-2.5-flash")

    client.assert_called_once_with("gemini-2.5-flash", 0, None)


def test_auto_provider_keeps_deepseek_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CONFIG.llm, "provider", "auto")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with patch("utils.llm.ChatOpenAI") as client:
        load_llm("deepseek-chat")

    client.assert_called_once_with(
        model="deepseek-chat",
        temperature=0,
        base_url="https://openrouter.ai/api/v1",
        reasoning_effort="none",
        extra_body={"chat_template_kwargs": {"thinking": False}},
    )


@pytest.mark.parametrize(
    ("model_name", "client_name"),
    [("llama3", "ChatOllama"), ("custom-model", "ChatNVIDIA")],
)
def test_auto_provider_keeps_local_and_default_routes(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    client_name: str,
) -> None:
    monkeypatch.setattr(CONFIG.llm, "provider", "auto")
    with patch(f"utils.llm.{client_name}") as client:
        load_llm(model_name)

    client.assert_called_once()


def test_enrichment_retry_override_disables_google_sdk_retries() -> None:
    with patch("utils.llm.ChatGoogleGenerativeAI") as client:
        load_llm("gemini-flash", provider="google", max_retries=0)

    client.assert_called_once_with(
        model="gemini-flash",
        temperature=0,
        thinking_budget=0,
        include_thoughts=False,
        retries=0,
    )
