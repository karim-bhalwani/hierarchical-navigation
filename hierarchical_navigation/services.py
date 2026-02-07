"""Core services for the Hierarchical Navigation system.

This module contains the main service classes that orchestrate document
processing, routing, answer generation, and verification.

Classes:
    DomainDetectionService: Detect document domain for prompt customization.
    MarkItDownParserService: Extract text from PDF/DOCX files.
    HierarchicalNavigationOrchestrator: Main pipeline coordinator.
    HierarchicalRouterService: Route questions to relevant sections.
    AnswerGeneratorService: Generate answers with citations.
    VerificationService: Verify answer accuracy using LLM-as-judge.

Functions:
    _log_cache_stats: Extract and log Azure OpenAI cache statistics.

Example:
    >>> from hierarchical_navigation.services import HierarchicalNavigationOrchestrator
    >>> orchestrator = HierarchicalNavigationOrchestrator(settings, prompt_manager)
    >>> structure = orchestrator.process_document(file_bytes, "doc.pdf")
    >>> answer, verification = orchestrator.answer_question("What is X?")
"""

import io
import json
import logging
import time
from typing import Literal

from markitdown import MarkItDown
from openai import AzureOpenAI

from hierarchical_navigation.annotation_service import AnnotationService
from hierarchical_navigation.chunking_service import (
    Chunk,
    RecursiveChunkingService,
    calculate_adaptive_chunk_size,
)
from hierarchical_navigation.config import Settings
from hierarchical_navigation.exceptions import (
    AnswerGenerationError,
    DocumentParsingError,
    DomainDetectionError,
    RoutingError,
    VerificationError,
)
from hierarchical_navigation.logging_config import get_stage_logger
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
from hierarchical_navigation.query_classifier import (
    QueryComplexityClassifier,
    get_routing_params_for_complexity,
)
from hierarchical_navigation.utils import count_tokens, generate_table_of_contents

logger = logging.getLogger(__name__)


def _log_cache_stats(response, context: str = "") -> tuple[int, int]:
    """
    Extract and log Azure OpenAI prompt caching statistics.

    Azure OpenAI automatically caches prompts with identical prefixes (≥1024 tokens).
    This function extracts cache hit information from the response usage data.

    Args:
        response: The OpenAI API response object.
        context: Optional context string for the log message (e.g., "Answer Generation").

    Returns:
        Tuple of (total_tokens, cached_tokens) for tracking.
    """
    if not response.usage:
        return 0, 0

    total_tokens = response.usage.total_tokens
    prompt_tokens = response.usage.prompt_tokens
    cached_tokens = 0

    # Azure OpenAI returns cached_tokens in prompt_tokens_details
    if (
        hasattr(response.usage, "prompt_tokens_details")
        and response.usage.prompt_tokens_details
    ):
        cached_tokens = (
            getattr(response.usage.prompt_tokens_details, "cached_tokens", 0) or 0
        )

    if cached_tokens > 0:
        cache_pct = (cached_tokens / prompt_tokens * 100) if prompt_tokens > 0 else 0
        ctx_str = f" ({context})" if context else ""
        logger.info(
            "[cache] 🎯 Cache HIT%s: %d/%d prompt tokens cached (%.0f%%)",
            ctx_str,
            cached_tokens,
            prompt_tokens,
            cache_pct,
        )
    else:
        # Only log cache miss for requests with enough tokens to potentially cache
        if prompt_tokens >= 1024:
            ctx_str = f" ({context})" if context else ""
            logger.debug(
                "[cache] Cache MISS%s: 0/%d cached (prefix may differ)",
                ctx_str,
                prompt_tokens,
            )

    return total_tokens, cached_tokens


class DomainDetectionService:
    """Service for detecting document domain using LLM analysis.

    Analyzes document content to classify it into a domain category
    (legal, finance, technical, compliance, corporate, hr_policy, or generic).
    This classification enables domain-specific prompt selection.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt template retrieval.
        client: Azure OpenAI client instance.

    Example:
        >>> service = DomainDetectionService(settings, prompt_manager)
        >>> result = service.detect_domain(markdown_content)
        >>> print(result.domain)  # 'legal'
    """

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize the DomainDetectionService.

        Args:
            settings: Application settings containing API keys and model configs.
            prompt_manager: Manager for retrieving system and user prompts.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def detect_domain(
        self, markdown_content: str, max_tokens_sample: int = 2000
    ) -> DomainDetectionResult:
        """
        Analyzes the first N tokens of the document to determine its domain.

        Args:
            markdown_content: The full raw text of the document.
            max_tokens_sample: Number of tokens to sample for detection (default: 2000).

        Returns:
            DomainDetectionResult: Object containing domain, confidence, and reasoning.

        Raises:
            DomainDetectionError: If the LLM call fails or returns invalid JSON.
        """
        if not self.settings.enable_domain_detection:
            logger.info("Domain detection disabled, returning generic.")
            return DomainDetectionResult(
                domain="generic",
                confidence="high",
                reasoning="Domain detection disabled in settings.",
            )

        # Extract snippet: Take start and middle to get better context
        # Estimate chars (4 per token)
        total_chars = max_tokens_sample * 4
        chunk_size = total_chars // 2

        start_chunk = markdown_content[:chunk_size]

        middle_start = len(markdown_content) // 2
        middle_chunk = markdown_content[middle_start : middle_start + chunk_size]

        if len(markdown_content) > chunk_size * 2:
            document_excerpt = f"{start_chunk}\n\n...[skipped]...\n\n{middle_chunk}"
        else:
            document_excerpt = markdown_content

        system_prompt = self.prompt_manager.get_system_prompt("domain_detection")
        user_prompt = self.prompt_manager.get_user_prompt(
            "domain_detection", document_excerpt=document_excerpt
        )

        try:
            logger.info(
                "Detecting domain using %s", self.settings.domain_detection_model
            )
            response = self.client.chat.completions.create(
                model=self.settings.domain_detection_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,  # Low temp for deterministic classification
            )

            response_content = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if response.usage else 0

            if not response_content:
                raise DomainDetectionError("Received empty response from LLM")

            data = json.loads(response_content)

            return DomainDetectionResult(
                domain=data.get("domain", "generic").lower(),
                confidence=data.get("confidence", "low").lower(),
                reasoning=data.get("reasoning", "No reasoning provided"),
                tokens_used=tokens_used,
            )

        except json.JSONDecodeError as e:
            logger.error("Failed to parse domain detection JSON: %s", e)
            raise DomainDetectionError(
                f"Invalid JSON response from detection model: {e}"
            ) from e
        except Exception as e:
            logger.error("Domain detection failed: %s", e)
            raise DomainDetectionError(f"LLM call failed: {str(e)}") from e


class MarkItDownParserService:
    """Service for extracting text from documents using Microsoft MarkItDown.

    Converts PDF, DOCX, and other document formats to plain text/markdown
    for downstream processing. Uses Microsoft's MarkItDown library for
    reliable text extraction.

    Attributes:
        md: The MarkItDown converter instance.

    Example:
        >>> parser = MarkItDownParserService()
        >>> text = parser.extract_text(file_bytes, "document.pdf")
    """

    def __init__(self):
        """Initialize the MarkItDown converter."""
        self.md = MarkItDown()

    def extract_text(self, file_bytes: bytes, filename: str) -> str:
        """Extracts raw text content from PDF/DOCX using MarkItDown.

        Args:
            file_bytes: The raw binary data of the file.
            filename: The name of the file (for extension detection).

        Returns:
            Extracted plain text content.

        Raises:
            DocumentParsingError: If extraction fails or returns empty content.
        """
        try:
            file_stream = io.BytesIO(file_bytes)
            ext = filename.split(".")[-1].lower() if "." in filename else ""

            result = self.md.convert_stream(file_stream, file_extension=ext)

            if not result or not result.text_content:
                raise DocumentParsingError("MarkItDown returned empty content.")

            logger.info(
                "Extracted %d characters from %s", len(result.text_content), filename
            )
            return result.text_content

        except Exception as e:
            logger.error("Error extracting text from %s: %s", filename, e)
            raise DocumentParsingError(f"Failed to extract text: {e}") from e


class HierarchicalNavigationOrchestrator:
    """Main orchestrator for the Hierarchical Navigation pipeline.

    Coordinates the complete document processing and question-answering flow:
    1. Document parsing and text extraction
    2. Domain detection for prompt customization
    3. Recursive chunking with adaptive sizing
    4. Semantic annotation and RAPTOR tree building
    5. Hierarchical routing for question answering
    6. Answer generation with citations
    7. Optional verification via LLM-as-judge

    This class serves as the primary entry point for the navigation system,
    managing state and orchestrating all sub-services.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        domain_service: Service for document domain detection.
        chunking_service: Service for mechanical text chunking.
        annotation_service: Service for semantic labeling.
        router_service: Service for hierarchical question routing.
        answer_service: Service for answer generation.
        verification_service: Service for answer verification.
        query_classifier: Classifier for query complexity.
        parser_service: Service for document text extraction.
        cached_structure: Currently loaded document structure.

    Example:
        >>> orchestrator = HierarchicalNavigationOrchestrator(settings, prompt_manager)
        >>> structure = orchestrator.process_document(file_bytes, "contract.pdf")
        >>> answer, verification = orchestrator.answer_question("What is the term?")
    """

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize the orchestrator with all necessary services.

        Args:
            settings: Application configuration settings.
            prompt_manager: Manager for prompt templates.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager

        # Services
        self.domain_service = DomainDetectionService(settings, prompt_manager)
        self.chunking_service = RecursiveChunkingService()
        self.annotation_service = AnnotationService(settings, prompt_manager)

        self.router_service = HierarchicalRouterService(
            settings, prompt_manager, self.chunking_service
        )
        self.answer_service = AnswerGeneratorService(settings, prompt_manager)
        self.verification_service = VerificationService(settings, prompt_manager)

        # Phase 1: Query Complexity Classifier
        self.query_classifier = QueryComplexityClassifier(settings, prompt_manager)

        # Local parser for raw text extraction
        self.parser_service = MarkItDownParserService()

        self.stage_log = get_stage_logger("orchestrator")
        self.cached_structure: DocumentStructure | None = None

        # Cached document context for prompt caching
        self._cached_document_context: str | None = None

    def process_document(self, file_bytes: bytes, filename: str) -> DocumentStructure:
        """Process a document through the full ingestion pipeline.

        Steps:
        1. Extract raw text from file bytes.
        2. Detect document domain.
        3. Split text into mechanical chunks (Level 0).
        4. Annotate chunks with semantic labels (Table of Contents).
        5. Build hierarchical structure object.

        Args:
            file_bytes: Raw binary content of the file.
            filename: Name of the file (used for extension detection).

        Returns:
            The fully processed and structured document.

        Raises:
            DocumentParsingError: If text extraction fails.
            DomainDetectionError: If domain analysis fails.
        """
        start_time = time.time()
        self.stage_log.stage_start("Text Extraction", f"Processing: {filename}")

        # 1. Extract Text
        self.stage_log.detail("File size", f"{len(file_bytes):,} bytes")
        self.stage_log.info("Using MarkItDown for local text extraction...")
        raw_text = self.parser_service.extract_text(file_bytes, filename)

        # 2. Domain Detection
        self.stage_log.stage_start("Domain Detection", "Classifying document type")
        domain_result = self.domain_service.detect_domain(raw_text)

        # Update Prompt Manager context
        if domain_result.domain != "generic":
            self.stage_log.info(
                f"Loading domain-specific prompts for '{domain_result.domain}'"
            )
            self.prompt_manager.reload_for_domain(domain_result.domain)

        self.stage_log.stage_end(
            "Domain Detection", f"{domain_result.domain} ({domain_result.confidence})"
        )

        # 3. Recursive Chunking (Mechanical)
        self.stage_log.stage_start(
            "Recursive Chunking", "Splitting document into mechanical tree"
        )

        # Calculate total tokens for adaptive chunking
        total_tokens = count_tokens(raw_text)

        # Determine chunking parameters based on document size
        if self.settings.enable_adaptive_chunking:
            min_tokens, target_chunks, tier = calculate_adaptive_chunk_size(
                total_tokens=total_tokens,
                small_threshold=self.settings.adaptive_chunking_small_threshold,
                medium_threshold=self.settings.adaptive_chunking_medium_threshold,
                large_threshold=self.settings.adaptive_chunking_large_threshold,
                chunk_size_small=self.settings.adaptive_chunk_size_small,
                chunk_size_medium=self.settings.adaptive_chunk_size_medium,
                chunk_size_large=self.settings.adaptive_chunk_size_large,
                chunk_size_xlarge=self.settings.adaptive_chunk_size_xlarge,
            )
            self.stage_log.detail("Adaptive Chunking Tier", tier)
            self.stage_log.detail(
                "Calculated Chunk Size",
                str(min_tokens) if min_tokens > 0 else "no chunking",
            )
        else:
            min_tokens = self.settings.min_tokens_per_chunk
            target_chunks = self.settings.target_chunks
            self.stage_log.detail(
                "Adaptive Chunking", "disabled (using fixed settings)"
            )

        # Handle very small documents (no chunking needed)
        if min_tokens == 0:
            # Create single chunk for entire document
            chunks = [
                Chunk(
                    id=0,
                    text=raw_text,
                    hierarchy_path="0",
                    token_count=total_tokens,
                    level=0,
                )
            ]
            self.stage_log.detail("Small Document", "loaded as single section")
        else:
            chunks = self.chunking_service.split_document(
                raw_text,
                target_chunks=target_chunks,
                min_tokens_per_chunk=min_tokens,
            )
        self.stage_log.detail("Chunks Created", str(len(chunks)))

        # 4. Annotation (Semantic) + Cross-Reference Detection
        annotation_mode = (
            "parallel" if self.settings.enable_batch_annotation else "sequential"
        )
        self.stage_log.stage_start(
            "Chunk Annotation",
            f"Generating semantic labels ({annotation_mode} mode)",
        )
        if self.settings.enable_batch_annotation:
            self.stage_log.detail(
                "Batch Processing",
                f"{self.settings.batch_annotation_max_concurrency} concurrent workers",
            )
        annotated_chunks = self.annotation_service.annotate_chunks(
            chunks, domain=domain_result.domain
        )

        # Count cross-references and defined terms detected
        total_cross_refs = sum(len(c.cross_references) for c in annotated_chunks)
        total_defined_terms = sum(len(c.defined_terms) for c in annotated_chunks)
        if self.settings.enable_cross_reference_detection and total_cross_refs > 0:
            self.stage_log.detail("Cross-References Detected", str(total_cross_refs))
        if total_defined_terms > 0:
            self.stage_log.detail("Defined Terms Detected", str(total_defined_terms))

        # Convert mechanical chunks to HierarchicalSection model (Level 1)
        base_sections = []
        for chunk in annotated_chunks:
            # Create a section ID based on mechanical path
            section_id = f"chunk_{chunk.id}"

            # Use the generated label as title
            title = chunk.semantic_label or f"Section {chunk.id}"

            base_sections.append(
                HierarchicalSection(
                    section_id=section_id,
                    section_title=title,
                    hierarchy_level=1,
                    content=chunk.text,
                    parent_id=None,
                    children_ids=[],
                    token_count=chunk.token_count,
                    cross_references=chunk.cross_references
                    if self.settings.enable_cross_reference_detection
                    else [],
                    defined_terms=chunk.defined_terms,
                )
            )

        # 5. Build RAPTOR Tree (Hierarchical Summaries)
        if self.settings.enable_raptor_tree:
            self.stage_log.stage_start(
                "RAPTOR Tree Building", "Generating hierarchical summaries"
            )
            all_sections = self.annotation_service.build_raptor_tree(
                base_sections, group_size=self.settings.raptor_group_size
            )
            self.stage_log.stage_end(
                "RAPTOR Tree Building",
                f"Tree depth: {all_sections[-1].hierarchy_level if all_sections else 1}",
            )
        else:
            all_sections = base_sections

        # Build Metadata
        metadata = DocumentMetadata(
            filename=filename, total_pages=0, total_tokens=count_tokens(raw_text)
        )

        # Cache the structure for Q&A
        structure = DocumentStructure(
            metadata=metadata,
            sections=all_sections,
            section_hierarchy={},  # Can be populated if needed for visualizers
            table_of_contents=generate_table_of_contents(all_sections),
            detected_domain=domain_result.domain,
            domain_confidence=domain_result.confidence,
        )

        self.cached_structure = structure

        # Build and cache document context for prompt caching
        if self.settings.cache_document_context:
            self._cached_document_context = self._build_document_context(structure)

        total_time = time.time() - start_time
        self.stage_log.stage_end(
            "Processing",
            "Finalized %d sections in %.2fs" % (len(all_sections), total_time),
        )

        return structure

    def _build_document_context(self, structure: DocumentStructure) -> str:
        """Build cacheable document context string for prompt caching.

        Creates a comprehensive document context that includes metadata,
        table of contents, section summaries, cross-references, and
        optionally content previews. This context is prefixed to all
        LLM calls to enable Azure OpenAI prompt caching.

        When warm context is enabled, includes richer section information
        for better multi-turn conversation support.

        Args:
            structure: The processed DocumentStructure.

        Returns:
            Formatted context string optimized for prompt caching.
        """
        context_parts = [
            f"Document: {structure.metadata.filename}",
            f"Domain: {structure.detected_domain or 'generic'}",
            f"Total Sections: {len(structure.sections)}",
            f"Total Tokens: {structure.metadata.total_tokens:,}",
            "",
            "=" * 60,
            "TABLE OF CONTENTS:",
            "=" * 60,
            structure.table_of_contents,
            "",
        ]

        # Build section map with cross-references and defined terms
        context_parts.append("=" * 60)
        context_parts.append("SECTION INDEX:")
        context_parts.append("=" * 60)

        # Group sections by hierarchy level for cleaner display
        level_1_sections = [s for s in structure.sections if s.hierarchy_level == 1]

        for section in level_1_sections:
            section_info = f"• [{section.section_id}] {section.section_title}"

            # Add cross-references if available
            if section.cross_references:
                refs = ", ".join(section.cross_references[:3])
                section_info += f"\n    ↪ References: {refs}"

            # Add defined terms if available
            if section.defined_terms:
                terms = ", ".join(section.defined_terms[:5])
                section_info += f"\n    📖 Defines: {terms}"

            context_parts.append(section_info)

        # Include content previews for warm context mode
        if (
            self.settings.enable_warm_context
            and self.settings.warm_context_include_content_preview
        ):
            context_parts.append("")
            context_parts.append("=" * 60)
            context_parts.append("SECTION PREVIEWS:")
            context_parts.append("=" * 60)

            current_tokens = count_tokens("\n".join(context_parts))
            max_preview_tokens = (
                self.settings.warm_context_max_tokens - current_tokens - 500
            )

            # Calculate tokens per section for preview
            if level_1_sections and max_preview_tokens > 0:
                tokens_per_section = max(
                    100, max_preview_tokens // len(level_1_sections)
                )

                for section in level_1_sections:
                    # Estimate characters (roughly 4 chars per token)
                    preview_chars = tokens_per_section * 4
                    preview = section.content[:preview_chars]
                    if len(section.content) > preview_chars:
                        preview = preview.rsplit(" ", 1)[0] + "..."

                    context_parts.append(f"\n--- {section.section_id} ---")
                    context_parts.append(preview)

        full_context = "\n".join(context_parts)

        # Log context stats with stage logger for visibility
        context_tokens = count_tokens(full_context)
        if self.settings.enable_warm_context:
            self.stage_log.step(
                f"Warm Context: {context_tokens:,} tokens (includes previews)"
            )
        else:
            self.stage_log.detail("Document Context", f"{context_tokens:,} tokens")

        # Also log to standard logger for log files
        logger.info(
            "[warm-context] Built document context: %d tokens (%s mode)",
            context_tokens,
            "warm" if self.settings.enable_warm_context else "standard",
        )

        return full_context

    def clear_cache(self) -> None:
        """Clear all cached document data and reset orchestrator state.

        This method should be called when the user wants to start fresh
        with a new document or reset the session state.
        """
        self.cached_structure = None
        self._cached_document_context = None

    def get_warm_context(self) -> str | None:
        """Get the current warm document context for multi-turn conversations.

        Returns the cached document context that can be reused across
        multiple questions for the same document. This enables:
        1. Faster response times (prompt caching)
        2. Better context continuity in conversations
        3. Reduced token costs via Azure OpenAI caching

        Returns:
            The cached document context string, or None if no document loaded.
        """
        return self._cached_document_context

    def refresh_warm_context(self) -> str | None:
        """Refresh the warm document context.

        Rebuilds the cached document context, useful when:
        1. Settings have changed (e.g., warm_context_include_content_preview)
        2. Force regeneration is needed

        Returns:
            The refreshed document context string, or None if no document loaded.
        """
        if not self.cached_structure:
            return None

        self._cached_document_context = self._build_document_context(
            self.cached_structure
        )
        return self._cached_document_context

    def get_context_stats(self) -> dict[str, int | str | None]:
        """Get statistics about the current document and context.

        Returns:
            Dictionary containing context statistics for monitoring.
        """
        if not self.cached_structure:
            return {
                "document_loaded": False,
                "filename": None,
                "total_sections": 0,
                "total_tokens": 0,
                "context_tokens": 0,
                "domain": None,
            }

        context_tokens = (
            count_tokens(self._cached_document_context)
            if self._cached_document_context
            else 0
        )

        return {
            "document_loaded": True,
            "filename": self.cached_structure.metadata.filename,
            "total_sections": len(self.cached_structure.sections),
            "total_tokens": self.cached_structure.metadata.total_tokens,
            "context_tokens": context_tokens,
            "domain": self.cached_structure.detected_domain,
        }

    def _route_with_retry(
        self,
        question: str,
        routing_params: dict,
        document_context: str | None = None,
    ) -> RoutingResult:
        """
        Routes a question with retry-on-low-confidence support.

        Args:
            question: The user's question.
            routing_params: Parameters from query classification.

        Returns:
            RoutingResult from routing (possibly after retries).
        """
        max_retries = (
            self.settings.max_routing_retries
            if routing_params.get("enable_retry", False)
            and self.settings.enable_routing_retry
            else 0
        )
        use_exhaustive = routing_params.get("use_exhaustive_mode", False)
        max_sections = routing_params.get(
            "max_sections", self.settings.standard_max_sections
        )
        max_depth = routing_params.get("max_depth", 2)

        retry_count = 0
        best_result = None

        while retry_count <= max_retries:
            # Use exhaustive mode prompt if flagged
            routing_result = self.router_service.route_question(
                question,
                self.cached_structure,
                max_depth=max_depth,
                exhaustive_mode=use_exhaustive,
                max_sections=max_sections,
                document_context=document_context,
            )

            # Update retry metadata
            routing_result.retry_count = retry_count
            routing_result.exhaustive_mode = use_exhaustive

            # Check confidence for retry decision
            if routing_result.routing_confidence != "low" or retry_count >= max_retries:
                best_result = routing_result
                break

            # Log retry attempt
            self.stage_log.step(
                f"⚠️ Low confidence routing (attempt {retry_count + 1}/{max_retries + 1}), retrying..."
            )

            # Expand search on retry
            max_sections = min(max_sections + 3, self.settings.exhaustive_max_sections)
            use_exhaustive = True  # Switch to exhaustive on retry
            retry_count += 1

        if best_result and retry_count > 0:
            self.stage_log.detail("Retries Used", str(retry_count))

        return best_result or routing_result

    def answer_question(
        self, question: str, verify: bool = True
    ) -> tuple[Answer, VerificationResult | None]:
        """Answers a question using the hierarchical RAG pipeline.

        Args:
            question: The user's query.
            verify: Whether to run the LLM-as-judge verification step.

        Returns:
            A tuple of (Answer, Optional[VerificationResult]).

        Raises:
            ValueError: If no document has been processed yet.
            RoutingError: If navigation fails.
            AnswerGenerationError: If synthesis fails.
            VerificationError: If verification fails.
        """
        if not self.cached_structure:
            raise ValueError("No document loaded. call process_document first.")

        # ═══════════════════════════════════════════════════════════════════
        # PHASE 1: Query Complexity Classification
        # ═══════════════════════════════════════════════════════════════════
        classification = None
        if self.settings.enable_query_classification:
            self.stage_log.stage_start(
                "Query Classification", "Analyzing question complexity"
            )
            classification = self.query_classifier.classify(
                question, use_llm=self.settings.query_classifier_use_llm
            )
            self.stage_log.detail("Complexity", classification.complexity)
            self.stage_log.detail("Is Multi-hop", str(classification.is_multi_hop))
            self.stage_log.detail("Is Exhaustive", str(classification.is_exhaustive))
            self.stage_log.detail("Confidence", classification.confidence)
            self.stage_log.stage_end(
                "Query Classification",
                f"{classification.complexity} (multi-hop={classification.is_multi_hop})",
            )

        # Get routing parameters based on classification
        routing_params = (
            get_routing_params_for_complexity(classification)
            if classification
            else {
                "max_sections": self.settings.standard_max_sections,
                "max_depth": 2,
                "use_exhaustive_mode": False,
                "enable_retry": self.settings.enable_routing_retry,
            }
        )

        # ═══════════════════════════════════════════════════════════════════
        # STAGE 4: Hierarchical Routing (with retry support)
        # ═══════════════════════════════════════════════════════════════════
        self.stage_log.stage_start(
            "Hierarchical Routing", f"Question: {question[:60]}..."
        )
        self.stage_log.model_call(
            self.settings.router_model,
            "Navigate document structure to find relevant sections",
        )
        self.stage_log.detail(
            "Mode",
            "EXHAUSTIVE" if routing_params.get("use_exhaustive_mode") else "STANDARD",
        )
        self.stage_log.detail(
            "Max Sections", str(routing_params.get("max_sections", 5))
        )

        # Route with retry support (or decomposition if multi-hop)
        if (
            classification
            and classification.is_multi_hop
            and classification.sub_queries
        ):
            self.stage_log.step(
                f"Multi-hop detected: decomposing into {len(classification.sub_queries)} sub-queries"
            )
            all_selected_sections = []
            combined_scratchpad = (
                f"MULTI-HOP DECOMPOSITION:\nOriginal Question: {question}\n"
            )
            total_tokens = 0

            for i, sub_query in enumerate(classification.sub_queries):
                self.stage_log.step(f"Routing sub-query {i + 1}: {sub_query}")
                sub_result = self._route_with_retry(
                    sub_query,
                    routing_params,
                    document_context=self._cached_document_context,
                )

                # Collect sections
                if sub_result.selected_sections:
                    all_selected_sections.extend(sub_result.selected_sections)

                combined_scratchpad += (
                    f"\n--- Sub-query {i + 1}: {sub_query} ---\n"
                    f"{sub_result.scratchpad_history}\n"
                )
                total_tokens += sub_result.total_tokens_used

            # De-duplicate sections by ID
            seen_ids = set()
            unique_sections = []
            for s in all_selected_sections:
                if s.section_id not in seen_ids:
                    unique_sections.append(s)
                    seen_ids.add(s.section_id)

            # Check for sub-query convergence: if multiple sub-queries yielded
            # fewer unique sections than expected, the sub-queries likely converged
            # on the same content. Fall back to routing the original question.
            min_expected_sections = min(len(classification.sub_queries), 2)
            if len(unique_sections) < min_expected_sections:
                self.stage_log.warning(
                    f"Sub-query convergence detected: {len(classification.sub_queries)} sub-queries "
                    f"yielded only {len(unique_sections)} unique section(s). "
                    f"Falling back to original question routing."
                )
                # Route the original question with broader parameters
                expanded_params = routing_params.copy()
                expanded_params["max_sections"] = max(
                    routing_params.get("max_sections", 5), 6
                )
                fallback_result = self._route_with_retry(
                    question,
                    expanded_params,
                    document_context=self._cached_document_context,
                )
                # Merge fallback sections with any existing unique sections
                for s in fallback_result.selected_sections or []:
                    if s.section_id not in seen_ids:
                        unique_sections.append(s)
                        seen_ids.add(s.section_id)
                combined_scratchpad += (
                    f"\n--- FALLBACK: Original question (expanded search) ---\n"
                    f"{fallback_result.scratchpad_history}\n"
                )
                total_tokens += fallback_result.total_tokens_used

            # Create a synthetic routing result
            routing_result = RoutingResult(
                selected_section_ids=list(seen_ids),
                selected_sections=unique_sections,
                routing_reasoning=combined_scratchpad,
                routing_depth=routing_params.get("max_depth", 2),
                scratchpad_history=combined_scratchpad,
                total_tokens_used=total_tokens,
                routing_confidence="high" if seen_ids else "low",
            )
        else:
            # Route with retry support
            routing_result = self._route_with_retry(
                question, routing_params, document_context=self._cached_document_context
            )

        # Show scratchpad/reasoning
        self.stage_log.scratchpad(
            routing_result.scratchpad_history or "No scratchpad recorded"
        )

        # Retrieve sections
        section_map = {s.section_id: s for s in self.cached_structure.sections}
        selected_sections = []

        self.stage_log.step(
            f"Router selected {len(routing_result.selected_section_ids)} section(s)"
        )

        # Use returned section objects if available (handles dynamically created sections)
        if routing_result.selected_sections:
            selected_sections = routing_result.selected_sections
            for section in selected_sections:
                self.stage_log.detail(
                    "✓ Selected", f"{section.section_id}: {section.section_title[:40]}"
                )
        else:
            # Fallback for backward compatibility
            for sid in routing_result.selected_section_ids:
                if sid in section_map:
                    selected_sections.append(section_map[sid])
                    self.stage_log.detail(
                        "✓ Selected", f"{sid}: {section_map[sid].section_title[:40]}"
                    )
                else:
                    self.stage_log.warning(f"Section ID '{sid}' not found in document")

        if not selected_sections:
            self.stage_log.warning("No valid sections found, using fallback")
            fallback_sections = self.cached_structure.sections[:3]
            if fallback_sections:
                selected_sections = fallback_sections
                for s in fallback_sections:
                    self.stage_log.detail("Fallback", s.section_id)

        self.stage_log.stage_end(
            "Hierarchical Routing", f"{len(selected_sections)} sections selected"
        )

        # ═══════════════════════════════════════════════════════════════════
        # STAGE 5: Answer Generation
        # ═══════════════════════════════════════════════════════════════════
        self.stage_log.stage_start(
            "Answer Generation", "Synthesizing answer from selected sections"
        )

        total_context_tokens = sum(s.token_count for s in selected_sections)
        self.stage_log.detail("Context tokens", f"{total_context_tokens:,}")
        self.stage_log.model_call(
            self.settings.answer_model,
            "Generate answer with citations",
            tokens_in=total_context_tokens,
        )

        answer = self.answer_service.generate_answer(
            question,
            selected_sections,
            routing_result.scratchpad_history,
            document_context=self._cached_document_context,
        )

        self.stage_log.detail("Answer length", f"{len(answer.text)} chars")
        self.stage_log.detail(
            "Source sections",
            f"{len(answer.source_sections)} sections available for verification",
        )

        self.stage_log.stage_end(
            "Answer Generation",
            f"{len(answer.text)} chars",
        )

        # ═══════════════════════════════════════════════════════════════════
        # STAGE 6: Verification (Optional)
        # ═══════════════════════════════════════════════════════════════════
        verification = None
        if verify:
            self.stage_log.stage_start("Answer Verification", "LLM-as-Judge validation")
            self.stage_log.model_call(
                self.settings.reasoning_model,
                "Verify answer accuracy against source sections",
            )

            verification = self.verification_service.verify_answer(
                question,
                answer,
                selected_sections,
                document_context=self._cached_document_context,
            )

            status = "✅ ACCURATE" if verification.is_accurate else "❌ INACCURATE"
            self.stage_log.detail("Verdict", status)
            self.stage_log.detail("Confidence", verification.confidence)
            self.stage_log.detail("Explanation", verification.explanation[:100] + "...")

            self.stage_log.stage_end("Answer Verification", status)

        return answer, verification


class HierarchicalRouterService:
    """Service for routing questions to relevant document sections.

    Implements hierarchical navigation through document structure to find
    sections most relevant to answering a user's question. Uses a
    multi-pass approach:
    1. Reasoning pass: Build scratchpad with navigation logic
    2. Selection pass: Choose relevant section IDs
    3. Recursion: Drill down into children if needed

    Supports exhaustive mode for comprehensive searches and retry-on-
    low-confidence for improved accuracy.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        client: Azure OpenAI client instance.
        chunking_service: Optional service for dynamic sub-splitting.

    Example:
        >>> router = HierarchicalRouterService(settings, prompt_manager)
        >>> result = router.route_question(question, structure, max_depth=2)
        >>> print(result.selected_section_ids)
    """

    def __init__(
        self,
        settings: Settings,
        prompt_manager: PromptManager,
        chunking_service: RecursiveChunkingService | None = None,
    ):
        """
        Initialize the router service.

        Args:
            settings: Application settings.
            prompt_manager: Prompt manager for templates.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )
        self.chunking_service = chunking_service

        # Initialize instance attributes for routing state
        self.stage_log = get_stage_logger("router")
        self._exhaustive_mode: bool = False
        self._max_sections: int = 5
        self._routing_confidence: Literal["high", "medium", "low"] = "medium"

    def route_question(
        self,
        question: str,
        structure: DocumentStructure,
        max_depth: int = 2,
        exhaustive_mode: bool = False,
        max_sections: int = 5,
        document_context: str | None = None,
    ) -> RoutingResult:
        """
        Routes a question to relevant sections using hierarchical navigation.

        Implements the routing pattern:
        1. Reasoning (Scratchpad)
        2. Selection (Section IDs)
        3. Recursion (Drill-down if needed)

        Args:
            question: The user's question.
            structure: The structured document to route against.
            max_depth: Maximum recursion depth for drilling down (default: 2).
            exhaustive_mode: If True, use exhaustive search prompts for comprehensive coverage.
            max_sections: Maximum number of sections to select.

        Returns:
            RoutingResult: Object containing selected sections and reasoning history.
        """
        self.stage_log.stage_start(
            "Hierarchical Routing", "Navigating document structure"
        )

        # Store mode for use in recursive calls
        self._exhaustive_mode = exhaustive_mode
        self._max_sections = max_sections
        self._routing_confidence = "medium"  # Will be updated during selection

        # Initial state
        initial_scratchpad = ""

        # Start recursion with top-level sections
        # In a full hierarchical model, we start with sections that have no parent or hierarchy level 1
        top_level_sections = [
            s for s in structure.sections if s.hierarchy_level == 1 or not s.parent_id
        ]

        # Fallback if no hierarchy detected (e.g. flat text)
        if not top_level_sections:
            top_level_sections = structure.sections[:10]  # Take first 10 chunks

        self.stage_log.detail("Max Depth", str(max_depth))
        self.stage_log.detail("Top-level sections", str(len(top_level_sections)))
        self.stage_log.detail("Mode", "EXHAUSTIVE" if exhaustive_mode else "STANDARD")

        all_sections_map_local = {s.section_id: s for s in structure.sections}

        selected_ids, final_scratchpad, total_tokens = self._navigate_recursively(
            question=question,
            candidate_sections=top_level_sections,
            all_sections_map=all_sections_map_local,
            current_depth=0,
            max_depth=max_depth,
            current_scratchpad=initial_scratchpad,
            document_context=document_context,
        )

        self.stage_log.stage_end(
            "Hierarchical Routing", f"Selected {len(selected_ids)} sections"
        )

        # Retrieve the actual section objects from our local map (which includes dynamic chunks)
        selected_sections_objects = [
            all_sections_map_local[sid]
            for sid in selected_ids
            if sid in all_sections_map_local
        ]

        result = RoutingResult(
            selected_section_ids=selected_ids,
            selected_sections=selected_sections_objects,
            routing_reasoning=final_scratchpad,  # The final scratchpad contains the cumulative reasoning
            routing_depth=max_depth,
            scratchpad_history=final_scratchpad,
            total_tokens_used=total_tokens,
            routing_confidence=self._routing_confidence,
            exhaustive_mode=exhaustive_mode,
        )

        # ═══════════════════════════════════════════════════════════════════
        # CROSS-REFERENCE ROUTING: Add referenced sections via "hop" navigation
        # ═══════════════════════════════════════════════════════════════════
        if self.settings.enable_cross_reference_routing:
            result = self._add_cross_referenced_sections(result, all_sections_map_local)

        return result

    def _add_cross_referenced_sections(
        self,
        routing_result: RoutingResult,
        all_sections_map: dict[str, HierarchicalSection],
    ) -> RoutingResult:
        """Add cross-referenced sections to routing result via HopRAG pattern.

        When a selected section references other sections (e.g., "as defined in
        Section 7.2", "see Exhibit A"), this method follows those references
        to include logically connected but semantically distant sections.

        Args:
            routing_result: The initial routing result.
            all_sections_map: Map of section_id to HierarchicalSection.

        Returns:
            Updated RoutingResult with additional cross-referenced sections.
        """
        if not routing_result.selected_sections:
            return routing_result

        # Note: max_hops reserved for future multi-hop implementation
        max_additions = self.settings.max_cross_reference_additions

        # Track already selected section IDs
        selected_ids = set(routing_result.selected_section_ids)
        sections_to_add: list[HierarchicalSection] = []
        hop_reasoning: list[str] = []

        # Process cross-references from selected sections
        for section in routing_result.selected_sections:
            if not section.cross_references:
                continue

            for cross_ref in section.cross_references[:max_additions]:
                # Try to find the referenced section by matching patterns
                matched_section = self._resolve_cross_reference(
                    cross_ref, all_sections_map
                )

                if matched_section and matched_section.section_id not in selected_ids:
                    sections_to_add.append(matched_section)
                    selected_ids.add(matched_section.section_id)
                    hop_reasoning.append(
                        f"HopRAG: Added '{matched_section.section_id}' via "
                        f"cross-reference from '{section.section_id}' → '{cross_ref}'"
                    )

                    # Respect max additions limit
                    if len(sections_to_add) >= max_additions:
                        break

            if len(sections_to_add) >= max_additions:
                break

        # Update routing result if we found cross-referenced sections
        if sections_to_add:
            self.stage_log.step(
                f"Cross-Reference Routing: added {len(sections_to_add)} section(s) via HopRAG"
            )
            for reason in hop_reasoning:
                self.stage_log.detail("↪", reason)

            # Create updated result
            updated_sections = list(routing_result.selected_sections) + sections_to_add
            updated_ids = list(routing_result.selected_section_ids) + [
                s.section_id for s in sections_to_add
            ]
            hop_scratchpad = (
                routing_result.scratchpad_history
                + "\n\n[Cross-Reference Hop]:\n"
                + "\n".join(hop_reasoning)
            )

            return RoutingResult(
                selected_section_ids=updated_ids,
                selected_sections=updated_sections,
                routing_reasoning=hop_scratchpad,
                routing_depth=routing_result.routing_depth,
                scratchpad_history=hop_scratchpad,
                total_tokens_used=routing_result.total_tokens_used,
                routing_confidence=routing_result.routing_confidence,
                exhaustive_mode=routing_result.exhaustive_mode,
                retry_count=routing_result.retry_count,
            )

        return routing_result

    def _resolve_cross_reference(
        self,
        cross_ref: str,
        all_sections_map: dict[str, HierarchicalSection],
    ) -> HierarchicalSection | None:
        """Resolve a cross-reference string to a section.

        Attempts to match cross-reference patterns like:
        - "Section 7.2" → chunk containing Section 7.2
        - "Article 5" → chunk containing Article 5
        - "Exhibit A" → chunk with Exhibit A in title

        Args:
            cross_ref: The cross-reference string (e.g., "Section 7.2").
            all_sections_map: Map of all available sections.

        Returns:
            The matched HierarchicalSection or None if not found.
        """
        cross_ref_lower = cross_ref.lower().strip()

        # Try direct ID match first
        for _section_id, section in all_sections_map.items():
            # Check if cross-ref appears in section title (semantic label)
            if cross_ref_lower in section.section_title.lower():
                return section

            # Check if section contains the referenced section number
            # Look for patterns like "Section 7.2", "Article 5", "§ 29"
            section_title_lower = section.section_title.lower()

            # Extract reference number/identifier
            ref_parts = cross_ref_lower.split()
            if len(ref_parts) >= 2:
                # e.g., ["section", "7.2"] or ["article", "5"]
                ref_type = ref_parts[0]
                ref_num = ref_parts[1].strip("()")

                # Check if this section's label indicates it contains this reference
                if ref_type in section_title_lower and ref_num in section_title_lower:
                    return section

                # Check "(Contains: Section 7.2)" pattern in semantic label
                contains_pattern = f"contains: {ref_num}"
                if contains_pattern in section_title_lower:
                    return section

        return None

    def _navigate_recursively(
        self,
        question: str,
        candidate_sections: list[HierarchicalSection],
        all_sections_map: dict[str, HierarchicalSection],
        current_depth: int,
        max_depth: int,
        current_scratchpad: str,
        document_context: str | None = None,
    ) -> tuple[list[str], str, int]:
        """Recursive function to drill down into sections.

        Args:
            question: The question to answer.
            candidate_sections: List of sections to evaluate at this level.
            all_sections_map: Lookup map for all sections in document.
            current_depth: Current recursion depth.
            max_depth: Maximum allowed depth.
            current_scratchpad: Accumulated reasoning history.

        Returns:
            A tuple of (selected_ids, updated_scratchpad, tokens_used).

        Raises:
            RoutingError: If the routing LLM call fails.
        """
        tokens_used = 0
        indent = "  " * current_depth

        if not candidate_sections:
            return [], current_scratchpad, tokens_used

        self.stage_log.step(
            f"{indent}Depth {current_depth}: Analyzing {len(candidate_sections)} sections"
        )

        # Prepare the hierarchy/sections text for the prompt
        # We show ID and Title for the candidates
        sections_list_text = "\n".join(
            [f"- {s.section_id}: {s.section_title}" for s in candidate_sections]
        )

        # ═══════════════════════════════════════════════════════════════════
        # PREPARE MESSAGES (With Prompt Caching Support)
        # ═══════════════════════════════════════════════════════════════════
        sys_prompt = self.prompt_manager.get_system_prompt("routing")
        user_prompt = self.prompt_manager.get_user_prompt(
            "routing",
            question=question,
            scratchpad=current_scratchpad,
            hierarchy=sections_list_text,  # Focus on current layer
            depth=current_depth,
            sections=sections_list_text,
        )

        messages = [{"role": "system", "content": sys_prompt}]

        # Inject Document Context as a static prefix message to trigger caching
        if document_context:
            messages.append(
                {
                    "role": "user",
                    "content": f"DOCUMENT CONTEXT (Table of Contents & Key Sections):\n\n{document_context}",
                }
            )

        # Get the tool definition
        tool_schema = self.prompt_manager.get_tool_schema("routing")
        # OpenAI tool format
        tools = [{"type": "function", "function": tool_schema}]

        try:
            # Force the model to use the scratchpad tool first
            # We append the specific routing prompt AFTER the static context
            messages_p1 = messages + [{"role": "user", "content": user_prompt}]

            response_p1 = self.client.chat.completions.create(
                model=self.settings.router_model,
                messages=messages_p1,
                tools=tools,
                tool_choice={
                    "type": "function",
                    "function": {"name": "update_scratchpad"},
                },
                temperature=0.2,
            )

            # Log cache statistics for routing pass 1
            p1_total, _p1_cached = _log_cache_stats(
                response_p1, f"Routing P1 Depth {current_depth}"
            )
            tokens_used += p1_total
            tool_calls = response_p1.choices[0].message.tool_calls

            new_reasoning = ""
            if tool_calls and tool_calls[0].function.arguments:
                arguments = tool_calls[0].function.arguments
                if not isinstance(arguments, str):
                    raise RoutingError(
                        "Expected string arguments from tool call",
                        context={"arguments_type": type(arguments).__name__},
                    )
                args = json.loads(arguments)
                new_reasoning = args.get("reasoning", "")
                self.stage_log.detail(f"{indent}Reasoning", new_reasoning[:100] + "...")

            # Update scratchpad
            updated_scratchpad = (
                current_scratchpad + f"\n[Depth {current_depth}]: {new_reasoning}"
            )

        except Exception as e:
            logger.error("Routing Pass 1 (Reasoning) failed: %s", e)
            # Fallback: keep existing scratchpad
            updated_scratchpad = current_scratchpad

        # ═══════════════════════════════════════════════════════════════════
        # PASS 2: Select Sections (with exhaustive mode and confidence)
        # ═══════════════════════════════════════════════════════════════════
        # Choose prompt based on exhaustive mode
        prompt_key = (
            "exhaustive_routing"
            if getattr(self, "_exhaustive_mode", False)
            else "routing_with_confidence"
        )

        # Try to get the enhanced prompt, fall back to standard routing if not available
        try:
            sys_prompt_p2 = self.prompt_manager.get_system_prompt(prompt_key)
            user_prompt_p2 = self.prompt_manager.get_user_prompt(
                prompt_key,
                question=question,
                scratchpad=updated_scratchpad,
                hierarchy=sections_list_text,
                depth=current_depth,
                sections=sections_list_text,
            )
        except KeyError:
            # Fall back to standard routing prompt
            user_prompt_p2 = self.prompt_manager.get_user_prompt(
                "routing",
                question=question,
                scratchpad=updated_scratchpad,
                hierarchy=sections_list_text,
                depth=current_depth,
                sections=sections_list_text,
            )
            sys_prompt_p2 = sys_prompt

        try:
            # Build messages for Pass 2 with caching support
            messages_p2 = [{"role": "system", "content": sys_prompt_p2}]
            if document_context:
                messages_p2.append(
                    {
                        "role": "user",
                        "content": f"DOCUMENT CONTEXT (Table of Contents & Key Sections):\n\n{document_context}",
                    }
                )
            messages_p2.append({"role": "user", "content": user_prompt_p2})

            response_p2 = self.client.chat.completions.create(
                model=self.settings.router_model,
                messages=messages_p2,
                response_format={"type": "json_object"},
                temperature=0.2,
            )

            # Log cache statistics for routing pass 2
            p2_total, _p2_cached = _log_cache_stats(
                response_p2, f"Routing P2 Depth {current_depth}"
            )
            tokens_used += p2_total
            content = response_p2.choices[0].message.content
            if content is None:
                raise RoutingError("Received empty content from router model")

            if not isinstance(content, str):
                raise RoutingError(
                    "Expected string content from router model",
                    context={"content_type": type(content).__name__},
                )
            data = json.loads(content)

            # Extract confidence from response (for retry-on-low-confidence)
            response_confidence = data.get("confidence", "medium")
            if response_confidence in ["high", "medium", "low"]:
                self._routing_confidence = response_confidence

            selected_ids = data.get("section_ids", [])
            # Filter valid IDs
            valid_ids = [sid for sid in selected_ids if sid in all_sections_map]

            if not valid_ids:
                logger.warning(
                    "No valid sections selected at logical depth %d", current_depth
                )
                return [], updated_scratchpad, tokens_used

            self.stage_log.detail(f"{indent}Selected", str(valid_ids))

            # ═══════════════════════════════════════════════════════════════════
            # RECURSION CHECK
            # ═══════════════════════════════════════════════════════════════════
            final_selected_ids = []

            # If we reached max depth, just return these sections
            if current_depth >= max_depth:
                return valid_ids, updated_scratchpad, tokens_used

            # Otherwise, for each selected section, drill down into its children
            children_to_explore = []
            for sid in valid_ids:
                section = all_sections_map[sid]
                # If section has children, add them to exploration list
                # Use intersection with all_sections_map to be safe
                children = [
                    all_sections_map[cid]
                    for cid in section.children_ids
                    if cid in all_sections_map
                ]

                # DYNAMIC CHUNKING: If no children exist but we want to go deeper, split on the fly
                if not children and self.chunking_service and current_depth < max_depth:
                    children = self._dynamically_split_section(
                        section, all_sections_map, indent
                    )

                if children:
                    children_to_explore.extend(children)
                else:
                    # Leaf node (or chosen node with no children), keep it
                    final_selected_ids.append(sid)

            # If we have children to explore, recurse
            if children_to_explore:
                child_selected_ids, child_scratchpad, child_tokens = (
                    self._navigate_recursively(
                        question,
                        children_to_explore,
                        all_sections_map,
                        current_depth + 1,
                        max_depth,
                        updated_scratchpad,
                    )
                )
                final_selected_ids.extend(child_selected_ids)
                updated_scratchpad = child_scratchpad
                tokens_used += child_tokens

            return final_selected_ids, updated_scratchpad, tokens_used

        except Exception as e:
            logger.error("Routing Pass 2 (Selection) failed: %s", e)
            raise RoutingError(f"Routing failed at depth {current_depth}: {e}") from e

    def _dynamically_split_section(
        self,
        section: HierarchicalSection,
        all_sections_map: dict[str, HierarchicalSection],
        indent: str = "",
    ) -> list[HierarchicalSection]:
        """Splits a section into smaller sub-sections on the fly.

        Args:
            section: The parent section to split.
            all_sections_map: The shared section registry to update.
            indent: Formatting indent for logs.

        Returns:
            List of newly created HierarchicalSection objects.
        """
        children = []
        # Infer a clean path from ID (remove "chunk_" prefix if present)
        clean_path = section.section_id.replace("chunk_", "")

        # Create a temporary Chunk model for the splitter
        parent_chunk = Chunk(
            id=0,
            text=section.content,
            hierarchy_path=clean_path,
            token_count=section.token_count,
            level=max(0, section.hierarchy_level - 1),
        )

        try:
            # Split into sub-chunks using configurable parameters
            sub_chunks = self.chunking_service.sub_split_chunk(
                parent_chunk,
                target_subchunks=self.settings.dynamic_split_target_subchunks,
                min_tokens=self.settings.dynamic_split_min_tokens,
            )

            for sub in sub_chunks:
                # Create new section ID (e.g. "3.0", "3.1")
                sub_id = sub.hierarchy_path

                child_section = HierarchicalSection(
                    section_id=sub_id,
                    section_title=f"Section {sub_id}",
                    hierarchy_level=section.hierarchy_level + 1,
                    content=sub.text,
                    parent_id=section.section_id,
                    children_ids=[],
                    token_count=sub.token_count,
                )
                children.append(child_section)
                # Register this new section in the map
                all_sections_map[sub_id] = child_section

                self.stage_log.detail(f"{indent}  ↳ Created sub-section", sub_id)

        except Exception as e:
            logger.warning("Dynamic splitting failed for %s: %s", section.section_id, e)

        return children


class AnswerGeneratorService:
    """Service for generating citation-backed answers from document sections.

    Synthesizes answers to user questions using selected document sections
    as context. Generates responses with inline citations referencing
    source sections.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        client: Azure OpenAI client instance.

    Example:
        >>> service = AnswerGeneratorService(settings, prompt_manager)
        >>> answer = service.generate_answer(question, sections, scratchpad)
        >>> print(answer.text, answer.citations)
    """

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize answer generator.

        Args:
            settings: App configuration.
            prompt_manager: Prompt template manager.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def generate_answer(
        self,
        question: str,
        selected_sections: list[HierarchicalSection],
        scratchpad: str,
        document_context: str | None = None,
    ) -> Answer:
        """
        Generates an answer using the provided sections as context.

        Args:
            question: The user's question.
            selected_sections: List of sections to use as ground truth.
            scratchpad: The routing reasoning to help focus the answer.

        Returns:
            The generated answer text with citations.

        Raises:
            AnswerGenerationError: If generation fails.
        """
        # Prepare context
        sections_text = "\n\n".join(
            [f"--- Section {s.section_id} ---\n{s.content}" for s in selected_sections]
        )

        sys_prompt = self.prompt_manager.get_system_prompt("answer_synthesis")
        user_prompt = self.prompt_manager.get_user_prompt(
            "answer_synthesis",
            question=question,
            scratchpad=scratchpad,
            sections_content=sections_text,
        )

        # Prepare messages with caching support
        messages = [{"role": "system", "content": sys_prompt}]
        if document_context:
            messages.append(
                {
                    "role": "user",
                    "content": f"DOCUMENT CONTEXT (Table of Contents & Key Sections):\n\n{document_context}",
                }
            )
        messages.append({"role": "user", "content": user_prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.settings.answer_model,
                messages=messages,
            )

            # Log cache statistics for answer generation
            total_tokens, _cached_tokens = _log_cache_stats(
                response, "Answer Generation"
            )

            answer_text = response.choices[0].message.content
            if answer_text is None:
                raise AnswerGenerationError("Received empty answer from model")

            if not isinstance(answer_text, str):
                raise AnswerGenerationError(
                    "Expected string answer from model",
                    context={"answer_type": type(answer_text).__name__},
                )

            return Answer(
                text=answer_text,
                citations=[],  # Citations removed - source sections shown separately for verification
                source_sections=selected_sections,
                model_used=self.settings.answer_model,
                tokens_used=total_tokens,
            )

        except Exception as e:
            logger.error("Answer generation failed: %s", e)
            raise AnswerGenerationError(f"Answer generation failed: {e}") from e


class VerificationService:
    """Service for verifying answer accuracy using LLM-as-a-judge.

    Validates generated answers against source sections to ensure
    factual accuracy and proper citation. Uses a reasoning model
    to assess whether the answer is supported by the evidence.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        client: Azure OpenAI client instance.

    Example:
        >>> service = VerificationService(settings, prompt_manager)
        >>> result = service.verify_answer(question, answer, sections)
        >>> if result.is_accurate:
        ...     print("Answer verified")
    """

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize verification service.

        Args:
            settings: App configuration.
            prompt_manager: Prompt template manager.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def verify_answer(
        self,
        question: str,
        answer: Answer,
        selected_sections: list[HierarchicalSection],
        document_context: str | None = None,
    ) -> VerificationResult:
        """
        Verifies the accuracy of an answer against its source sections.

        Args:
            question: The original question.
            answer: The generated answer object.
            selected_sections: The source sections used.

        Returns:
            Accuracy assessment with explanation.

        Raises:
            VerificationError: If verification fails.
        """
        sections_text = "\n\n".join(
            [f"--- Section {s.section_id} ---\n{s.content}" for s in selected_sections]
        )

        sys_prompt = self.prompt_manager.get_system_prompt("verification")
        user_prompt = self.prompt_manager.get_user_prompt(
            "verification",
            question=question,
            answer=answer.text,
            citations=", ".join(answer.citations),
            sections_content=sections_text,
        )

        try:
            # Use reasoning model if available (gpt-5-mini), else answer model
            model = self.settings.reasoning_model

            # Prepare messages with caching support
            messages = [{"role": "system", "content": sys_prompt}]
            if document_context:
                messages.append(
                    {
                        "role": "user",
                        "content": f"DOCUMENT CONTEXT (Table of Contents & Key Sections):\n\n{document_context}",
                    }
                )
            messages.append({"role": "user", "content": user_prompt})

            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
            )

            # Log cache statistics for verification
            total_tokens, _cached_tokens = _log_cache_stats(response, "Verification")

            content = response.choices[0].message.content
            if content is None:
                raise VerificationError(
                    "Received empty verification content from reasoning model"
                )

            if not isinstance(content, str):
                raise VerificationError(
                    "Expected string content from verification model",
                    context={"content_type": type(content).__name__},
                )
            data = json.loads(content)

            # Strict typing for literal
            confidence_raw = data.get("confidence", "low")
            confidence: Literal["high", "medium", "low"] = "low"

            if isinstance(confidence_raw, (float, int)):
                if confidence_raw > 0.8:
                    confidence = "high"
                elif confidence_raw > 0.5:
                    confidence = "medium"
            else:
                conf_str = str(confidence_raw).lower()
                if conf_str in ["high", "medium", "low"]:
                    confidence = conf_str  # type: ignore

            return VerificationResult(
                is_accurate=data.get("is_accurate", False),
                explanation=data.get("explanation", "No explanation"),
                confidence=confidence,
                source_sections=selected_sections,
                tokens_used=total_tokens,
            )

        except Exception as e:
            logger.error("Verification failed: %s", e)
            raise VerificationError(f"Verification call failed: {e}") from e
