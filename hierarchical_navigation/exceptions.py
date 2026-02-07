"""Custom exceptions for the Hierarchical Navigation system.

This module defines a hierarchy of exceptions used throughout the application
for consistent error handling and meaningful error messages.

Example:
    >>> from hierarchical_navigation.exceptions import RoutingError
    >>> raise RoutingError("Failed to route question", context={"question": "..."})
"""

from typing import Any


class HierarchicalNavigationError(Exception):
    """Base exception for Hierarchical Navigation system.

    All custom exceptions in this package inherit from this base class,
    enabling consistent error handling and structured error information.

    Attributes:
        message: Human-readable error description.
        code: Machine-readable error code for categorization.
        context: Additional context data about the error.
    """

    def __init__(
        self,
        message: str,
        code: str = "UNKNOWN_ERROR",
        context: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            code: Machine-readable error code for categorization.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message)
        self.code = code
        self.context = context or {}


class DocumentParsingError(HierarchicalNavigationError):
    """Raised when document parsing or text extraction fails.

    This exception is raised when the system cannot extract text content
    from an uploaded document (PDF, DOCX, etc.).
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="PARSING_ERROR", context=context)


class DomainDetectionError(HierarchicalNavigationError):
    """Raised when domain detection fails.

    This exception is raised when the LLM-based domain detection
    cannot classify the document or returns invalid results.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="DOMAIN_DETECTION_ERROR", context=context)


class RoutingError(HierarchicalNavigationError):
    """Raised when hierarchical routing fails.

    This exception is raised when the routing service cannot navigate
    the document structure to find relevant sections for a question.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="ROUTING_ERROR", context=context)


class AnswerGenerationError(HierarchicalNavigationError):
    """Raised when answer generation fails.

    This exception is raised when the LLM-based answer synthesis
    cannot generate a response from the selected sections.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="ANSWER_ERROR", context=context)


class VerificationError(HierarchicalNavigationError):
    """Raised when answer verification fails.

    This exception is raised when the LLM-as-judge verification
    process cannot validate an answer against source sections.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="VERIFICATION_ERROR", context=context)


class ConfigError(HierarchicalNavigationError):
    """Raised when configuration or prompt loading fails.

    This exception is raised when prompt templates cannot be loaded
    or when required configuration values are missing.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error description.
            context: Optional dictionary of additional context data.
        """
        super().__init__(message, code="CONFIG_ERROR", context=context)
