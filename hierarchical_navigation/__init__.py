"""Hierarchical Navigation System for Document Intelligence.

This package provides a production-ready Retrieval-Augmented Generation (RAG)
system that uses hierarchical document structure for intelligent question
routing and answer synthesis.

Key Components:
    HierarchicalNavigationOrchestrator: Main orchestrator for the navigation pipeline.
    Settings: Configuration management via pydantic-settings.
    PromptManager: YAML-based prompt template management.

Example:
    >>> from hierarchical_navigation import HierarchicalNavigationOrchestrator
    >>> from hierarchical_navigation.config import get_settings
    >>> from hierarchical_navigation.prompt_manager import PromptManager
    >>>
    >>> settings = get_settings()
    >>> prompt_manager = PromptManager()
    >>> orchestrator = HierarchicalNavigationOrchestrator(settings, prompt_manager)
    >>>
    >>> # Process a document
    >>> with open("document.pdf", "rb") as f:
    ...     structure = orchestrator.process_document(f.read(), "document.pdf")
    >>>
    >>> # Answer questions
    >>> answer, verification = orchestrator.answer_question(
    ...     "What are the key terms defined in this document?"
    ... )
"""

from hierarchical_navigation.config import Settings, get_settings
from hierarchical_navigation.exceptions import (
    AnswerGenerationError,
    ConfigError,
    DocumentParsingError,
    DomainDetectionError,
    HierarchicalNavigationError,
    RoutingError,
    VerificationError,
)
from hierarchical_navigation.models import (
    Answer,
    DocumentMetadata,
    DocumentStructure,
    DomainDetectionResult,
    HierarchicalSection,
    RoutingResult,
    VerificationResult,
)
from hierarchical_navigation.prompt_manager import PromptManager
from hierarchical_navigation.services import HierarchicalNavigationOrchestrator

__version__ = "0.1.0"

__all__ = [
    # Core classes
    "HierarchicalNavigationOrchestrator",
    "Settings",
    "get_settings",
    "PromptManager",
    # Data models
    "Answer",
    "DocumentMetadata",
    "DocumentStructure",
    "DomainDetectionResult",
    "HierarchicalSection",
    "RoutingResult",
    "VerificationResult",
    # Exceptions
    "HierarchicalNavigationError",
    "AnswerGenerationError",
    "ConfigError",
    "DocumentParsingError",
    "DomainDetectionError",
    "RoutingError",
    "VerificationError",
    # Version
    "__version__",
]
