"""Configuration management for the Hierarchical Navigation system.

This module provides centralized configuration using pydantic-settings,
supporting environment variable loading and .env file parsing.

Example:
    >>> from hierarchical_navigation.config import get_settings
    >>> settings = get_settings()
    >>> print(settings.azure_openai_endpoint)
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    This class defines all configuration options for the Hierarchical Navigation system.
    Settings are loaded from environment variables or a .env file.

    Attributes:
        azure_openai_endpoint: The Azure OpenAI service endpoint URL.
        azure_openai_api_key: API key for Azure OpenAI authentication.
        azure_openai_api_version: API version string for Azure OpenAI.
        azure_openai_deployment_gpt41_mini: Deployment name for GPT-4.1-mini model.
        azure_openai_deployment_gpt41: Deployment name for GPT-4.1 model.
        azure_openai_deployment_gpt5_mini: Deployment name for GPT-5-mini model.
        domain_detection_model: Model to use for document domain detection.
        structure_parser_model: Model for LLM-based structure extraction.
        router_model: Model for hierarchical routing decisions.
        answer_model: Model for answer generation.
        reasoning_model: Model for verification and reasoning tasks.
        enable_domain_detection: Whether to classify document domain.
        enable_query_classification: Whether to classify query complexity.
        enable_prompt_caching: Whether to use Azure OpenAI prompt caching.
        enable_routing_retry: Whether to retry on low-confidence routing.
        enable_raptor_tree: Whether to build RAPTOR-style summary trees.
        enable_adaptive_chunking: Whether to auto-adjust chunk size by doc size.
        enable_cross_reference_detection: Whether to detect cross-references.
        log_level: Logging verbosity level (DEBUG, INFO, WARNING, ERROR).
    """

    # Azure OpenAI Configuration
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_api_version: str = "2024-08-01-preview"

    # Model Deployments
    # Users should map their specific deployment names here
    azure_openai_deployment_gpt41_mini: str = "gpt-4.1-mini"
    azure_openai_deployment_gpt41: str = "gpt-4.1"
    azure_openai_deployment_gpt5_mini: str = "gpt-5-mini"

    # Application Logic - Model Selection
    # Which model functionality uses which deployment
    domain_detection_model: str = "gpt-4.1-nano"  # Maps to deployment
    structure_parser_model: str = "gpt-4.1-nano"  # LLM-based structure extraction
    router_model: str = "gpt-4.1-mini"  # Maps to deployment
    answer_model: str = "gpt-4.1"  # Maps to deployment
    reasoning_model: str = "gpt-5-mini"  # Maps to deployment

    # Structure Parser Settings
    structure_parser_batch_tokens: int = 6000  # ~15-20 pages per batch

    enable_domain_detection: bool = True

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 ENHANCEMENTS: Query Classification, Caching, Retry, Exhaustive
    # ═══════════════════════════════════════════════════════════════════════

    # Query Complexity Classification
    enable_query_classification: bool = True
    query_classifier_use_llm: bool = True  # Use LLM vs. heuristics only

    # Prompt Caching (Azure OpenAI)
    enable_prompt_caching: bool = True
    cache_document_context: bool = True  # Cache annotated chunks for reuse

    # Retry on Low Confidence
    enable_routing_retry: bool = True
    max_routing_retries: int = 2
    low_confidence_threshold: str = "low"  # Retry if confidence is this or worse

    # Exhaustive Search Mode
    exhaustive_max_sections: int = 15  # More sections for exhaustive search
    standard_max_sections: int = 5  # Default section limit

    # PHASE 2 ENHANCEMENTS: RAPTOR Tree
    enable_raptor_tree: bool = True
    raptor_group_size: int = 5  # Number of sections to summarize together

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2 ENHANCEMENTS: Adaptive Chunking & Cross-Reference Detection
    # ═══════════════════════════════════════════════════════════════════════

    # Adaptive Chunking - automatically adjust chunk size based on document size
    enable_adaptive_chunking: bool = True
    # Thresholds for document size tiers (in tokens)
    adaptive_chunking_small_threshold: int = 3000  # Below this: single chunk
    adaptive_chunking_medium_threshold: int = 20000  # Below this: 500 token chunks
    adaptive_chunking_large_threshold: int = 100000  # Below this: 800 token chunks
    # Token sizes for each tier
    adaptive_chunk_size_small: int = 0  # 0 = don't chunk, use whole document
    adaptive_chunk_size_medium: int = 500  # Precise alignment for medium docs
    adaptive_chunk_size_large: int = 800  # Balanced for large docs
    adaptive_chunk_size_xlarge: int = 1000  # For very large docs (>100k tokens)

    # Cross-Reference Detection - identify references between sections
    enable_cross_reference_detection: bool = True

    # Cross-Reference Routing - use detected cross-refs for "hop" navigation
    # When enabled, if a selected section references other sections, those
    # referenced sections are automatically included in the routing result.
    enable_cross_reference_routing: bool = True
    max_cross_reference_hops: int = 1  # Maximum number of "hops" to follow
    max_cross_reference_additions: int = 3  # Max sections to add per hop

    # Batch Annotation - parallel annotation for faster ingestion
    enable_batch_annotation: bool = True
    batch_annotation_size: int = 5  # Number of chunks to annotate in parallel
    batch_annotation_max_concurrency: int = 5  # Max concurrent API calls

    # Dynamic Splitting - parameters for on-the-fly section splitting during routing
    dynamic_split_target_subchunks: int = (
        6  # Number of sub-chunks when dynamically splitting
    )
    dynamic_split_min_tokens: int = 150  # Minimum tokens per sub-chunk

    # Full-Document Warm Context - pre-load for multi-turn conversations
    enable_warm_context: bool = True
    warm_context_max_tokens: int = 50000  # Max tokens to include in warm context
    warm_context_include_content_preview: bool = (
        True  # Include section content previews
    )

    # Chunking Configuration (used when adaptive chunking is disabled)
    # Smaller chunks = better section alignment but more LLM calls
    # Larger chunks = better context but sections may blend together
    # Recommended: 500 for legal/compliance, 800 for technical, 1000 for general
    target_chunks: int = 20  # Target number of top-level chunks
    min_tokens_per_chunk: int = 500  # Minimum tokens per chunk (controls granularity)
    annotation_char_limit: int = 4000  # Characters to send to annotator per chunk

    # LangSmith Tracing (Optional)
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str = ""
    langsmith_project: str = "hierarchical-navigation"

    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Allow extra fields in .env
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings instance.

    This function returns a singleton Settings instance, cached using
    functools.lru_cache to avoid repeated environment variable parsing.

    Returns:
        Settings: The application configuration object.

    Raises:
        pydantic.ValidationError: If required settings are missing or invalid.
    """
    return Settings()
