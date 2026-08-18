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


def load_llm(
    model_name: str = "gemini-2.5-pro",
    temperature: float = 0,
) -> BaseChatModel:
    """Initialize and return the appropriate language model based on the name.

    Args:
        model_name: Name of the model to be used
        temperature: Temperature setting for the model

    Returns:
        Instance of the configured language model
    """
    model_lower = model_name.lower()

    if model_lower.startswith("azure/"):
        # Strip the "azure/" prefix to get the deployment name
        deployment = model_name.split("/", 1)[1]
        return load_azure_openai_model(deployment, temperature=temperature)
    if "gemini" in model_lower:
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            thinking_budget=0,
            include_thoughts=False,
        )
    if "deepseek" in model_lower or "gpt" in model_lower:
        # Fallback to OpenAI compatible endpoint (e.g. OpenRouter)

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
        )
    if "llama" in model_lower:
        return ChatOllama(
            model=model_name, temperature=temperature, reasoning=False
        )
    return ChatNVIDIA(
        model=model_name,
        temperature=temperature,
        model_kwargs={"chat_template_kwargs": {"thinking": False}},
    )


def load_google_generative_ai_model(
    model_name: str = "gemini-2.5-pro",
    temperature: float = 0,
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
    )
