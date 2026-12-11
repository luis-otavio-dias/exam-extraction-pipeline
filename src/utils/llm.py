"""LLM utilities module.

This module provides utilities for loading and configuring
Large Language Models.
"""

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import SecretStr

from config import CONFIG, LLMProvider


class LLMProviderConfigurationError(ValueError):
    def __init__(self, field_name: str, requirement: str) -> None:
        super().__init__(f"{field_name} {requirement}")


def content_to_text(content: object) -> str:
    """Normalize a chat model response content into plain text."""
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                text_parts.append(block["text"])
            elif isinstance(block, str):
                text_parts.append(block)
        return "".join(text_parts)
    if isinstance(content, str):
        return content
    return str(content)


def load_llm(
    model_name: str = "gemini-2.5-pro",
    temperature: float = 0,
    provider: LLMProvider | None = None,
    max_retries: int | None = None,
) -> BaseChatModel:
    """Initialize and return the appropriate language model based on the name.

    Args:
        model_name: Name of the model to be used
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured language model
    """
    selected_provider = provider or CONFIG.llm.provider
    if selected_provider == "auto":
        return _load_auto_llm(model_name, temperature, max_retries)
    return _load_provider_llm(
        selected_provider, model_name, temperature, max_retries
    )


def _load_auto_llm(
    model_name: str,
    temperature: float,
    max_retries: int | None,
) -> BaseChatModel:
    model_lower = model_name.lower()
    if model_lower.startswith("azure/"):
        return load_azure_openai_model(
            model_name.split("/", 1)[1], temperature, max_retries
        )
    if "gemini" in model_lower:
        return load_google_generative_ai_model(
            model_name, temperature, max_retries
        )
    if "deepseek" in model_lower or "gpt" in model_lower:
        base_url = (
            os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
            if "deepseek" in model_lower
            else None
        )
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
            reasoning_effort="none",
            extra_body={"chat_template_kwargs": {"thinking": False}},
            **(
                {"max_retries": max_retries} if max_retries is not None else {}
            ),
        )
    if "llama" in model_lower:
        return load_ollama_model(model_name, temperature)
    return load_nvidia_model(model_name, temperature)


def _load_provider_llm(
    provider: LLMProvider,
    model_name: str,
    temperature: float,
    max_retries: int | None,
) -> BaseChatModel:
    model_lower = model_name.lower()
    if provider == "azure":
        deployment = (
            model_name.split("/", 1)[1]
            if model_lower.startswith("azure/")
            else model_name
        )
        return load_azure_openai_model(deployment, temperature, max_retries)
    if provider == "google":
        return load_google_generative_ai_model(
            model_name, temperature, max_retries
        )
    if provider == "nvidia":
        return load_nvidia_model(model_name, temperature)
    if provider == "ollama":
        return load_ollama_model(model_name, temperature)
    if provider == "openai_compatible":
        base_url = os.getenv("OPENAI_BASE_URL", "")
        if not base_url:
            field_name = "OPENAI_BASE_URL"
            requirement = "is required for openai_compatible provider"
            raise LLMProviderConfigurationError(field_name, requirement)
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
            **(
                {"max_retries": max_retries} if max_retries is not None else {}
            ),
        )
    if provider == "openai":
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            **(
                {"max_retries": max_retries} if max_retries is not None else {}
            ),
        )

    field_name = "LLM_PROVIDER"
    requirement = f"{provider} is not supported"
    raise LLMProviderConfigurationError(field_name, requirement)


def load_google_generative_ai_model(
    model_name: str = "gemini-2.5-pro",
    temperature: float = 0,
    max_retries: int | None = None,
) -> ChatGoogleGenerativeAI:
    """Initialize and return a ChatGoogleGenerativeAI language model.

    Args:
        model_name: Name of the model to be used
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured language model
    """
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        thinking_budget=0,
        include_thoughts=False,
        **({"retries": max_retries} if max_retries is not None else {}),
    )


def load_ollama_model(
    model_name: str,
    temperature: float = 0,
) -> ChatOllama:
    """Initialize and return a ChatOllama language model.

    Args:
        model_name: Name of the model to be used
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured language model
    """
    return ChatOllama(
        model=model_name, temperature=temperature, reasoning=False
    )


def load_nvidia_model(
    model_name: str,
    temperature: float = 0,
) -> ChatNVIDIA:
    """Initialize and return a ChatNVIDIA language model.

    Args:
        model_name: Name of the model to be used
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured language model
    """
    return ChatNVIDIA(
        model=model_name,
        temperature=temperature,
        model_kwargs={"chat_template_kwargs": {"thinking": False}},
    )


def load_azure_openai_model(
    model_name: str,
    temperature: float = 0,
    max_retries: int | None = None,
) -> AzureChatOpenAI:
    """Initialize and return an AzureChatOpenAI language model.

    Reads ``AZURE_OPENAI_ENDPOINT``, ``AZURE_OPENAI_API_KEY``, and
    ``OPENAI_API_VERSION`` / ``AZURE_OPENAI_API_VERSION`` from
    environment variables.

    Args:
        model_name: Azure deployment name (e.g. "gpt-4o")
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured Azure OpenAI language model
    """

    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
    api_version = os.getenv(
        "AZURE_OPENAI_API_VERSION",
        os.getenv("OPENAI_API_VERSION", "2024-02-01"),
    )

    return AzureChatOpenAI(
        azure_deployment=model_name,
        azure_endpoint=azure_endpoint,
        api_key=SecretStr(api_key),
        api_version=api_version,
        temperature=temperature,
        reasoning_effort="none",
        extra_body={"chat_template_kwargs": {"thinking": False}},
        **({"max_retries": max_retries} if max_retries is not None else {}),
    )
