"""Configuration module for the data extraction pipeline.

This module centralizes all configuration constants and settings,
making them easy to modify and maintain.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from dotenv import load_dotenv

load_dotenv()

LLMProvider = Literal[
    "auto",
    "google",
    "nvidia",
    "ollama",
    "openai",
    "azure",
    "openai_compatible",
]


class InvalidLLMConfigError(ValueError):
    def __init__(self, field_name: str, requirement: str) -> None:
        super().__init__(f"{field_name} {requirement}")


@dataclass
class ImageFilterConfig:
    """Configuration for image quality filters."""

    min_width: int = 300
    min_height: int = 300
    min_size_bytes: int = 10240  # 10 KB
    max_repetitions: int = 1
    min_unique_colors: int = 50
    max_aspect_ratio: float = 4.0
    min_aspect_ratio: float = 0.25


@dataclass
class PathConfig:
    """Configuration for file and directory paths."""

    # Base directories
    data_dir: Path = Path("data")
    output_dir: Path = Path("output_images")
    extracted_images_dir: Path = Path("extracted_images")
    temp_dir: Path = Path("temp")

    # Specific files
    exam_pdf_name: str = "prova.pdf"
    final_output_path: Path = Path("src/final_output.json")
    temp_text_file: str = "extracted_text.txt"

    @property
    def exam_pdf_path(self) -> Path:
        """Get the full path to the exam PDF."""
        return self.data_dir / self.exam_pdf_name

    @property
    def temp_text_path(self) -> Path:
        """Get the full path to the temporary text file."""
        return self.temp_dir / self.temp_text_file


@dataclass
class LLMConfig:
    """Configuration for Large Language Model settings."""

    model_name: str = "gemini-2.5-flash"
    provider: LLMProvider = "auto"
    temperature: float = 0
    max_concurrent_requests: int = 10
    requests_per_minute: int = 50
    max_retries: int = 3
    retry_base_delay: float = 2.0
    enrichment_batch_size: int = 5
    request_timeout_seconds: float = 30.0
    enrichment_timeout_seconds: float = 180.0

    def __post_init__(self) -> None:
        """Override with environment variables if set."""
        self.model_name = os.getenv("LLM_MODEL", self.model_name)
        provider = os.getenv("LLM_PROVIDER", self.provider)
        allowed_providers = {
            "auto",
            "google",
            "nvidia",
            "ollama",
            "openai",
            "azure",
            "openai_compatible",
        }
        if provider not in allowed_providers:
            field_name = "LLM_PROVIDER"
            requirement = (
                f"must be one of {', '.join(sorted(allowed_providers))}"
            )
            raise InvalidLLMConfigError(
                field_name,
                requirement,
            )
        self.provider = cast("LLMProvider", provider)
        env_temp = os.getenv("LLM_TEMPERATURE", self.temperature)
        self.temperature = float(env_temp)
        env_max = os.getenv(
            "MAX_CONCURRENT_REQUESTS", self.max_concurrent_requests
        )
        self.max_concurrent_requests = int(env_max)
        env_rpm = os.getenv("LLM_RPM", self.requests_per_minute)
        self.requests_per_minute = int(env_rpm)
        env_retries = os.getenv("LLM_MAX_RETRIES", self.max_retries)
        self.max_retries = int(env_retries)
        env_delay = os.getenv("LLM_RETRY_BASE_DELAY", self.retry_base_delay)
        self.retry_base_delay = float(env_delay)
        env_batch = os.getenv(
            "ENRICHMENT_BATCH_SIZE", self.enrichment_batch_size
        )
        self.enrichment_batch_size = int(env_batch)
        self.request_timeout_seconds = float(
            os.getenv(
                "LLM_REQUEST_TIMEOUT_SECONDS", self.request_timeout_seconds
            )
        )
        self.enrichment_timeout_seconds = float(
            os.getenv(
                "ENRICHMENT_TIMEOUT_SECONDS", self.enrichment_timeout_seconds
            )
        )
        positive_fields = (
            ("max_concurrent_requests", "MAX_CONCURRENT_REQUESTS"),
            ("requests_per_minute", "LLM_RPM"),
            ("max_retries", "LLM_MAX_RETRIES"),
            ("enrichment_batch_size", "ENRICHMENT_BATCH_SIZE"),
        )
        for name, env_name in positive_fields:
            if getattr(self, name) <= 0:
                raise InvalidLLMConfigError(env_name, "must be positive")
        for name in ("request_timeout_seconds", "enrichment_timeout_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                env_name = (
                    "LLM_REQUEST_TIMEOUT_SECONDS"
                    if name == "request_timeout_seconds"
                    else "ENRICHMENT_TIMEOUT_SECONDS"
                )
                raise InvalidLLMConfigError(
                    env_name, "must be positive and finite"
                )
        if (
            not math.isfinite(self.retry_base_delay)
            or self.retry_base_delay < 0
        ):
            field_name = "LLM_RETRY_BASE_DELAY"
            requirement = "must be nonnegative and finite"
            raise InvalidLLMConfigError(field_name, requirement)
        if not math.isfinite(self.temperature) or self.temperature < 0:
            field_name = "LLM_TEMPERATURE"
            requirement = "must be nonnegative and finite"
            raise InvalidLLMConfigError(field_name, requirement)


@dataclass
class QuestionConfig:
    """Configuration for question parsing and structuring."""

    # Regex patterns
    question_split_pattern: str = r"(QUESTÃO\s+\d+)"
    normalize_pattern: str = r"(\d+)"
    clean_pattern: str = r"(?i)(.+?)(?:\s?\1){3,}"

    # Answer key configuration
    answer_key_separator: str = "--- Answer Key ---"


@dataclass
class APIConfig:
    """Configuration for the FastAPI application."""

    secret_key: str = ""
    allowed_origins: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Override with environment variables if set."""
        self.secret_key = os.getenv("API_SECRET_KEY", self.secret_key)
        origins = os.getenv("ALLOWED_ORIGINS", "")
        if origins:
            self.allowed_origins = [
                o.strip() for o in origins.split(",") if o.strip()
            ]


@dataclass
class PipelineConfig:
    """Configuration for pipeline mode selection."""

    mode: Literal["dla", "llm", "hybrid"] = "dla"
    # "dla": DLA-first, LLM only as fallback for failed validations
    # "llm": Current LLM-heavy behavior (all chunks sent to LLM)
    # "hybrid": DLA-first, LLM enriches (area/topic classification)

    def __post_init__(self) -> None:
        """Override with environment variables if set."""
        self.mode = cast(
            "Literal['dla', 'llm', 'hybrid']",
            os.getenv("PIPELINE_MODE", "llm"),
        )


@dataclass
class AppConfig:
    """Main application configuration."""

    image_filter: ImageFilterConfig = field(default_factory=ImageFilterConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    question: QuestionConfig = field(default_factory=QuestionConfig)
    api: APIConfig = field(default_factory=APIConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


# Global configuration instance
CONFIG = AppConfig()
