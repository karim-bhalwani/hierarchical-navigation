"""Query Complexity Classifier for Hierarchical Navigation.

This module provides intelligent query classification to optimize routing
strategy and resource allocation based on question complexity.

Complexity Levels:
    simple: Factual lookup, single-section answer expected.
    standard: Moderate complexity, may require 2-3 sections.
    complex: Multi-hop reasoning, cross-section synthesis needed.
    exhaustive: "Find ALL instances" queries requiring comprehensive search.

Classes:
    QueryClassification: Pydantic model for classification results.
    QueryComplexityClassifier: Main classifier service.

Functions:
    get_routing_params_for_complexity: Convert classification to routing params.

Example:
    >>> from hierarchical_navigation.query_classifier import QueryComplexityClassifier
    >>> classifier = QueryComplexityClassifier(settings, prompt_manager)
    >>> result = classifier.classify("Compare sections 1 and 2")
    >>> print(result.complexity)  # 'complex'
"""

import json
import logging
import re
from typing import Any, Literal

from openai import AzureOpenAI
from pydantic import BaseModel

from hierarchical_navigation.config import Settings
from hierarchical_navigation.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


class QueryClassification(BaseModel):
    """Result of query complexity classification.

    Contains the classification result and routing recommendations
    based on the analyzed question patterns.

    Attributes:
        complexity: The complexity tier ('simple', 'standard', 'complex', 'exhaustive').
        is_multi_hop: Whether the question requires cross-section reasoning.
        is_exhaustive: Whether the question requires comprehensive search.
        is_comparison: Whether the question compares multiple items.
        is_definitional: Whether the question asks about term definitions.
        defined_term_target: The specific term being asked about, if any.
        sub_queries: Decomposed sub-queries for multi-hop questions.
        reasoning: Explanation of the classification decision.
        confidence: Confidence level of the classification.
        suggested_max_sections: Recommended number of sections to retrieve.
        suggested_routing_depth: Recommended navigation depth.
    """

    complexity: Literal["simple", "standard", "complex", "exhaustive"]
    is_multi_hop: bool
    is_exhaustive: bool
    is_comparison: bool
    is_definitional: bool = False  # Questions about definitions of terms
    defined_term_target: str = ""  # The term being asked about (e.g., "entity")
    sub_queries: list[str] = []
    reasoning: str
    confidence: Literal["high", "medium", "low"]
    suggested_max_sections: int
    suggested_routing_depth: int


class QueryComplexityClassifier:
    """Classifier for determining query complexity and routing strategy.

    Analyzes user questions using pattern matching heuristics and optional
    LLM-based classification to determine:
    - Complexity level (simple/standard/complex/exhaustive)
    - Whether multi-hop reasoning is required
    - Whether exhaustive search is needed
    - Recommended routing parameters

    The classification result is used to optimize routing behavior,
    adjusting search depth and breadth based on question characteristics.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        client: Azure OpenAI client instance.
        EXHAUSTIVE_PATTERNS: Patterns indicating comprehensive search needs.
        MULTI_HOP_PATTERNS: Patterns indicating cross-section reasoning.
        COMPLEX_PATTERNS: Patterns indicating analytical questions.
        DEFINITIONAL_PATTERNS: Patterns indicating definition queries.
        SECTION_REFERENCE_PATTERNS: Patterns indicating specific section queries.

    Example:
        >>> classifier = QueryComplexityClassifier(settings, prompt_manager)
        >>> result = classifier.classify("Compare sections 1 and 2")
        >>> print(result.complexity)  # 'complex'
        >>> print(result.is_comparison)  # True
    """

    # Question patterns that suggest specific complexity levels
    EXHAUSTIVE_PATTERNS = [
        "all",
        "every",
        "complete list",
        "comprehensive",
        "enumerate",
        "full list",
        "everything",
        "each",
        "any and all",
    ]

    MULTI_HOP_PATTERNS = [
        "compare",
        "relates to",
        "affects",
        "combined with",
        "connection between",
        "relationship between",
        "how does X impact Y",
        "versus",
        "vs",
        "difference between",
        "similar to",
    ]

    COMPLEX_PATTERNS = [
        "analyze",
        "synthesize",
        "evaluate",
        "assess",
        "implications",
        "consequences",
        "if...then",
        "would",
        "could",
        "should",
        "recommend",
        "suggest",
    ]

    # Patterns that indicate the question is about DEFINITIONS of terms
    # These need to route to chunks containing the "Definitions" section
    DEFINITIONAL_PATTERNS = [
        r"what is the definition of",
        r"how is ['\"](\w+)['\"] defined",
        r"how does the act define",
        r"what does ['\"](\w+)['\"] mean",
        r"does ['\"](\w+)['\"] include",
        r"does the definition of",
        r"is ['\"](\w+)['\"] defined as",
        r"define the term",
        r"meaning of ['\"](\w+)['\"]",
        r"is \w+ considered an?",  # "Is a charity considered an entity?"
        r"are \w+ considered",  # "Are charities considered entities?"
    ]

    # Patterns that indicate the question is asking about a SPECIFIC section
    # These need broader search because mechanical chunks may not align with section boundaries
    SECTION_REFERENCE_PATTERNS = [
        r"section \d+",  # Section 40, Section 3
        r"article \d+",  # Article 5
        r"part \d+",  # Part II, Part 3
        r"clause \d+",  # Clause 7
        r"paragraph \d+",  # Paragraph 3
        r"§\s*\d+",  # § 29
        r"\d+\(\d+\)",  # 3(1), 42(2)
    ]

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize the classifier.

        Args:
            settings: Application settings.
            prompt_manager: Prompt template manager.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def classify(self, question: str, use_llm: bool = True) -> QueryClassification:
        """
        Classifies a question's complexity.

        Args:
            question: The user's question.
            use_llm: Whether to use LLM for classification (vs. heuristics only).

        Returns:
            QueryClassification with complexity level and routing recommendations.
        """
        question_lower = question.lower()

        # Quick heuristic checks first
        is_exhaustive = self._check_exhaustive_patterns(question_lower)
        is_multi_hop = self._check_multi_hop_patterns(question_lower)
        is_comparison = (
            "compare" in question_lower
            or "versus" in question_lower
            or " vs " in question_lower
        )

        # If clear pattern match, skip LLM for speed
        if not use_llm:
            return self._heuristic_classification(
                question, is_exhaustive, is_multi_hop, is_comparison
            )

        # Use LLM for nuanced classification
        try:
            return self._llm_classification(question)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(
                "LLM classification failed, falling back to heuristics: %s", e
            )
            return self._heuristic_classification(
                question, is_exhaustive, is_multi_hop, is_comparison
            )

    def _check_exhaustive_patterns(self, question_lower: str) -> bool:
        """Check if question requires exhaustive search.

        Args:
            question_lower: Lowercase question text.

        Returns:
            True if exhaustive patterns are detected.
        """
        return any(pattern in question_lower for pattern in self.EXHAUSTIVE_PATTERNS)

    def _check_multi_hop_patterns(self, question_lower: str) -> bool:
        """Check if question requires multi-hop reasoning.

        Args:
            question_lower: Lowercase question text.

        Returns:
            True if multi-hop patterns are detected.
        """
        return any(pattern in question_lower for pattern in self.MULTI_HOP_PATTERNS)

    def _check_complex_patterns(self, question_lower: str) -> bool:
        """Check if question involves complex analysis.

        Args:
            question_lower: Lowercase question text.

        Returns:
            True if complex analysis patterns are detected.
        """
        return any(pattern in question_lower for pattern in self.COMPLEX_PATTERNS)

    def _check_section_reference(self, question_lower: str) -> bool:
        """Check if question references a specific section number.

        Questions like 'What does Section 40 say?' need broader search
        because mechanical chunks may not align with section boundaries.

        Args:
            question_lower: Lowercase question text.

        Returns:
            True if section reference patterns are detected.
        """
        return any(
            re.search(pattern, question_lower, re.IGNORECASE)
            for pattern in self.SECTION_REFERENCE_PATTERNS
        )

    def _check_definitional_patterns(self, question_lower: str) -> tuple[bool, str]:
        """Check if question is about definitions of terms.

        Questions like 'What is the definition of entity?' or 'Does entity include charities?'
        need to route to chunks containing the Definitions section.

        Returns:
            Tuple of (is_definitional, target_term) where target_term is the term being asked about.
        """
        for pattern in self.DEFINITIONAL_PATTERNS:
            match = re.search(pattern, question_lower, re.IGNORECASE)
            if match:
                # Try to extract the term being asked about
                # Look for quoted terms or common definition targets
                term_match = re.search(
                    r"['\"](\w+)['\"]|definition of (\w+)|define (\w+)|(\w+) include|(\w+) considered",
                    question_lower,
                )
                if term_match:
                    # Get the first non-None group
                    target_term = next((g for g in term_match.groups() if g), "")
                    return True, target_term
                return True, ""
        return False, ""

    def _heuristic_classification(
        self,
        question: str,
        is_exhaustive: bool,
        is_multi_hop: bool,
        is_comparison: bool,
    ) -> QueryClassification:
        """
        Classify using pattern matching heuristics only.

        Args:
            question: The user's question.
            is_exhaustive: Whether exhaustive patterns were found.
            is_multi_hop: Whether multi-hop patterns were found.
            is_comparison: Whether comparison patterns were found.

        Returns:
            QueryClassification based on heuristics.
        """
        question_lower = question.lower()
        is_complex = self._check_complex_patterns(question_lower)
        has_section_ref = self._check_section_reference(question_lower)
        is_definitional, target_term = self._check_definitional_patterns(question_lower)

        # Determine complexity level
        if is_exhaustive:
            complexity = "exhaustive"
            suggested_sections = 10  # Cast wide net
            suggested_depth = 2
        elif is_multi_hop or is_comparison:
            complexity = "complex"
            suggested_sections = 6
            suggested_depth = 2
        elif is_complex or has_section_ref:
            # Section references need wider search because mechanical chunks
            # may not align with document section boundaries
            complexity = "standard"
            suggested_sections = 5 if has_section_ref else 4
            suggested_depth = 2
        elif is_definitional:
            # Definitional questions need to find the definitions chunk
            # These are often in early sections, so boost section count
            complexity = "standard"
            suggested_sections = 5  # Wider search to find definitions
            suggested_depth = 2
        else:
            complexity = "simple"
            suggested_sections = 3
            suggested_depth = 1

        # Boost section count if referencing specific sections
        if has_section_ref and not is_exhaustive:
            suggested_sections = max(suggested_sections, 5)
            logger.info(
                "Question references specific section - boosting search to %d sections",
                suggested_sections,
            )

        # Log definitional detection
        if is_definitional:
            logger.info(
                "Question is definitional (target term: '%s') - ensuring definitions chunk is searchable",
                target_term,
            )

        return QueryClassification(
            complexity=complexity,
            is_multi_hop=is_multi_hop,
            is_exhaustive=is_exhaustive,
            is_comparison=is_comparison,
            is_definitional=is_definitional,
            defined_term_target=target_term,
            sub_queries=[question] if is_multi_hop else [],
            reasoning=f"Heuristic classification based on pattern matching. "
            f"Exhaustive={is_exhaustive}, MultiHop={is_multi_hop}, Comparison={is_comparison}, "
            f"SectionRef={has_section_ref}, Definitional={is_definitional}",
            confidence="medium",
            suggested_max_sections=suggested_sections,
            suggested_routing_depth=suggested_depth,
        )

    def _llm_classification(self, question: str) -> QueryClassification:
        """
        Classify using LLM for nuanced understanding.

        Args:
            question: The user's question.

        Returns:
            QueryClassification from LLM analysis.
        """
        # Get prompts from centralized YAML configuration (ADR-003)
        system_prompt = self.prompt_manager.get_system_prompt("query_classification")
        user_prompt = self.prompt_manager.get_user_prompt(
            "query_classification",
            question=question,
        )

        response = self.client.chat.completions.create(
            model=self.settings.domain_detection_model,  # Use fast model
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError("Empty response from classifier")

        data = json.loads(content)

        return QueryClassification(
            complexity=data.get("complexity", "standard"),
            is_multi_hop=data.get("is_multi_hop", False),
            is_exhaustive=data.get("is_exhaustive", False),
            is_comparison=data.get("is_comparison", False),
            sub_queries=data.get("sub_queries", []),
            reasoning=data.get("reasoning", "LLM classification"),
            confidence=data.get("confidence", "medium"),
            suggested_max_sections=data.get("suggested_max_sections", 5),
            suggested_routing_depth=data.get("suggested_routing_depth", 2),
        )


def get_routing_params_for_complexity(
    classification: QueryClassification,
) -> dict[str, Any]:
    """Generate routing parameters based on query classification.

    Converts a QueryClassification result into specific routing parameters
    that control the hierarchical navigation behavior. Parameters include
    section limits, depth, and relevance thresholds.

    Args:
        classification: The query classification result from the classifier.

    Returns:
        Dictionary containing:
            - max_sections: Maximum sections to retrieve
            - max_depth: Maximum navigation depth
            - use_exhaustive_mode: Whether to use comprehensive search
            - enable_retry: Whether to retry on low confidence
            - use_prompt_caching: Whether to cache prompts
            - relevance_threshold: Minimum relevance score

    Example:
        >>> params = get_routing_params_for_complexity(classification)
        >>> print(params['max_sections'])  # 8 for complex queries
    """
    base_params = {
        "max_sections": classification.suggested_max_sections,
        "max_depth": classification.suggested_routing_depth,
        "use_exhaustive_mode": classification.is_exhaustive,
        "enable_retry": classification.complexity in ["complex", "exhaustive"],
        "use_prompt_caching": True,  # Always enable for efficiency
    }

    # Complexity-specific adjustments
    if classification.complexity == "exhaustive":
        base_params["max_sections"] = 15  # Very wide search
        base_params["relevance_threshold"] = 0.3  # Lower threshold = more results
    elif classification.complexity == "complex":
        base_params["max_sections"] = 8
        base_params["relevance_threshold"] = 0.5
    elif classification.complexity == "simple":
        base_params["max_sections"] = 3
        base_params["relevance_threshold"] = 0.7  # Higher threshold = more precise

    # Multi-hop and comparison queries need broader search to ensure
    # sub-queries can retrieve diverse, non-overlapping context
    # (Fixes: Multi-hop comparison queries converging on insufficient context)
    if classification.is_multi_hop or classification.is_comparison:
        # Ensure at least 5 sections for multi-hop to allow divergent sub-query results
        base_params["max_sections"] = max(base_params.get("max_sections", 5), 5)
        # Enable retry for multi-hop since sub-queries may need refinement
        base_params["enable_retry"] = True

    return base_params
