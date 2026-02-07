from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DomainDetectionResult(BaseModel):
    """
    Model for the output of the domain detection service.

    Attributes:
        domain: The detected domain category.
        confidence: Confidence level of detection.
        reasoning: Explanation for the classification.
        tokens_used: Number of tokens consumed by the API call.
        timestamp: Time of detection.
    """

    domain: Literal[
        "legal",
        "finance",
        "technical",
        "compliance",
        "corporate",
        "hr_policy",
        "generic",
    ]
    confidence: Literal["high", "medium", "low"]
    reasoning: str
    tokens_used: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)


class DocumentMetadata(BaseModel):
    """
    Metadata about the processed document.

    Attributes:
        filename: Original filename.
        parse_timestamp: When formatting occurred.
        total_pages: Number of pages (if applicable/detectable).
        total_tokens: Total token count of raw text.
    """

    filename: str
    parse_timestamp: datetime = Field(default_factory=datetime.now)
    total_pages: int
    total_tokens: int


class HierarchicalSection(BaseModel):
    """
    Represents a single node in the document hierarchy tree.

    Attributes:
        section_id: Unique identifier (e.g., "1.1" or "chunk_5").
        section_title: Human-readable title or semantic label.
        hierarchy_level: Depth in the tree (1-based).
        content: The text content of this section.
        parent_id: ID of the parent section (None for root).
        children_ids: List of IDs of direct children.
        token_count: Number of tokens in this section's content.
        cross_references: List of references to other sections (e.g., "Section 7.2", "Article 5").
        defined_terms: List of terms defined in this section (e.g., "Entity", "Affiliate").
    """

    section_id: str
    section_title: str
    hierarchy_level: int
    content: str
    parent_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)
    token_count: int
    cross_references: list[str] = Field(default_factory=list)
    defined_terms: list[str] = Field(default_factory=list)


class DocumentStructure(BaseModel):
    """
    The complete structured representation of a document.

    Attributes:
        metadata: Document metadata.
        sections: Flat list of all sections.
        section_hierarchy: Map of section_id to parent_id.
        table_of_contents: Markdown formatted TOC.
        detected_domain: Domain determined during processing.
        domain_confidence: Confidence of domain detection.
    """

    metadata: DocumentMetadata
    sections: list[HierarchicalSection]
    section_hierarchy: dict[str, str]  # section_id -> parent_id
    table_of_contents: str
    detected_domain: str | None = None
    domain_confidence: str | None = None


class RoutingResult(BaseModel):
    """
    Result of the question routing process.

    Attributes:
        selected_section_ids: List of section IDs deemed relevant.
        routing_reasoning: The final scratchpad/reasoning trace.
        routing_depth: Max depth traversed.
        scratchpad_history: Full history of reasoning steps.
        total_tokens_used: Total tokens consumed by routing calls.
        routing_confidence: Confidence in the routing result (high/medium/low).
        exhaustive_mode: Whether exhaustive search mode was used.
        retry_count: Number of retry attempts made.
    """

    selected_section_ids: list[str]
    selected_sections: list["HierarchicalSection"] | None = None
    routing_reasoning: str
    routing_depth: int
    scratchpad_history: str
    total_tokens_used: int = 0
    routing_confidence: Literal["high", "medium", "low"] = "medium"
    exhaustive_mode: bool = False
    retry_count: int = 0


class Answer(BaseModel):
    """
    Generated answer to a user question.

    Attributes:
        text: The answer text.
        citations: Deprecated - always empty. Source sections shown separately.
        source_sections: The hierarchical sections used to generate the answer.
        model_used: Name of the model used to generate.
        tokens_used: Tokens consumed.
        timestamp: Generation time.
    """

    text: str
    citations: list[str] = Field(
        default_factory=list
    )  # Deprecated: source sections shown separately
    source_sections: list[HierarchicalSection] = Field(default_factory=list)
    model_used: str
    tokens_used: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)


class VerificationResult(BaseModel):
    """
    Output of the answer verification step.

    Attributes:
        is_accurate: Boolean verdict on accuracy.
        explanation: Detailed reasoning for the verdict.
        confidence: Confidence in the verification (high/medium/low).
        tokens_used: Tokens consumed by verification.
        timestamp: Verification time.

    Properties:
        display_verdict: Compound verdict combining accuracy and confidence for UI display.
            Returns tuple of (verdict_text, emoji, color) based on:
            - is_accurate=True + high/medium confidence → "Verified", "✅", "green"
            - is_accurate=True + low confidence → "Likely Accurate", "🟡", "orange"
            - is_accurate=False + high/medium confidence → "Inaccurate", "❌", "red"
            - is_accurate=False + low confidence → "Needs Review", "⚠️", "orange"
    """

    is_accurate: bool
    explanation: str
    confidence: Literal["high", "medium", "low"]
    source_sections: list[HierarchicalSection] = Field(default_factory=list)
    tokens_used: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)

    @property
    def display_verdict(self) -> tuple[str, str, str]:
        """
        Compute a compound verdict for UI display.

        Combines is_accurate and confidence into a single user-friendly verdict
        that avoids the confusing "Verified + Low Confidence" combination.

        Returns:
            Tuple of (verdict_text, emoji, color) for UI rendering.
        """
        if self.is_accurate:
            if self.confidence in ("high", "medium"):
                return ("Verified", "✅", "green")
            else:  # low confidence
                return ("Likely Accurate", "🟡", "orange")
        else:
            if self.confidence in ("high", "medium"):
                return ("Inaccurate", "❌", "red")
            else:  # low confidence
                return ("Needs Review", "⚠️", "orange")
