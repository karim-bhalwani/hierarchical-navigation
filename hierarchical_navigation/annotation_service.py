"""Annotation service for semantic labeling of document chunks.

This module provides services for enriching mechanical text chunks with
semantic metadata using LLM analysis. It generates table-of-contents style
labels, detects cross-references between sections, and identifies defined
terms.

The annotation process produces rich semantic labels that combine:
    - A primary label describing the section content
    - Topic tags extracted from the content
    - Section numbers contained within the chunk
    - Cross-references to other document sections
    - Defined terms for routing definition queries

Classes:
    AnnotationService: Service for annotating chunks and building RAPTOR trees.

Functions:
    build_rich_semantic_label: Helper to construct semantic labels from annotation data.

Example:
    >>> from hierarchical_navigation.annotation_service import AnnotationService
    >>> service = AnnotationService(settings, prompt_manager)
    >>> annotated_chunks = service.annotate_chunks(chunks, domain="legal")
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import AzureOpenAI

from hierarchical_navigation.chunking_service import Chunk
from hierarchical_navigation.config import Settings
from hierarchical_navigation.models import HierarchicalSection
from hierarchical_navigation.prompt_manager import PromptManager
from hierarchical_navigation.utils import count_tokens

logger = logging.getLogger(__name__)


def build_rich_semantic_label(
    label: str,
    topics: list[str] | None = None,
    section_numbers: list[str] | None = None,
    defined_terms: list[str] | None = None,
) -> str:
    """Build a rich semantic label from annotation components.

    Combines a primary label with optional topic tags, section numbers,
    and defined terms into a single descriptive string. This label is
    used for routing queries to relevant document sections.

    Args:
        label: The primary descriptive label for the content.
        topics: Optional list of topic keywords (max 3 displayed).
        section_numbers: Optional list of section IDs contained in the chunk
            (max 5 displayed).
        defined_terms: Optional list of terms defined in the chunk
            (max 5 displayed).

    Returns:
        A formatted string combining all metadata, e.g.:
        "Risk Factors [Litigation | Market Risk] (Contains: 3.1 | 3.2) (Defines: Entity | Affiliate)"

    Example:
        >>> build_rich_semantic_label(
        ...     "Definitions",
        ...     topics=["Legal Terms"],
        ...     section_numbers=["1.1", "1.2"],
        ...     defined_terms=["Entity", "Affiliate"]
        ... )
        'Definitions [Legal Terms] (Contains: 1.1 | 1.2) (Defines: Entity | Affiliate)'
    """
    topics = topics or []
    section_numbers = section_numbers or []
    defined_terms = defined_terms or []

    topics_str = " | ".join(topics[:3]) if topics else ""
    sections_str = " | ".join(section_numbers[:5]) if section_numbers else ""
    terms_str = " | ".join(defined_terms[:5]) if defined_terms else ""

    rich_label = label
    if topics_str:
        rich_label = f"{label} [{topics_str}]"
    if section_numbers:
        rich_label = f"{rich_label} (Contains: {sections_str})"
    if defined_terms:
        rich_label = f"{rich_label} (Defines: {terms_str})"

    return rich_label


class AnnotationService:
    """Service for generating semantic labels and metadata for document chunks.

    Creates the "Annotated Tree" by applying LLM-generated labels to
    mechanical text partitions. Also detects cross-references between
    sections and identifies defined terms for improved routing.

    Additionally supports building RAPTOR-style hierarchical summary trees
    that provide multi-level document abstraction.

    Attributes:
        settings: Application configuration settings.
        prompt_manager: Manager for prompt templates.
        client: Azure OpenAI client instance.

    Example:
        >>> service = AnnotationService(settings, prompt_manager)
        >>> annotated = service.annotate_chunks(chunks, domain="legal")
        >>> tree = service.build_raptor_tree(sections, group_size=5)
    """

    def __init__(self, settings: Settings, prompt_manager: PromptManager):
        """
        Initialize the annotation service.

        Args:
            settings: App configuration settings.
            prompt_manager: Prompt manager.
        """
        self.settings = settings
        self.prompt_manager = prompt_manager
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def annotate_chunks(
        self, chunks: list[Chunk], domain: str = "generic"
    ) -> list[Chunk]:
        """Generates a short semantic label/summary for each chunk.

        Supports batch annotation for faster processing when enabled.
        Uses ThreadPoolExecutor for parallel LLM calls with configurable concurrency.

        Args:
            chunks: List of mechanical chunks to annotate.
            domain: The detected domain of the document (guides the labeling style).

        Returns:
            The input chunks with the `semantic_label` field populated.

        Raises:
            Exception: If the OpenAI API call or JSON parsing fails.
        """
        logger.info(
            "Annotating %d chunks using %s",
            len(chunks),
            self.settings.structure_parser_model,
        )

        # Use batch annotation if enabled and we have multiple chunks
        if self.settings.enable_batch_annotation and len(chunks) > 1:
            return self._annotate_chunks_batch(chunks, domain)
        else:
            return self._annotate_chunks_sequential(chunks, domain)

    def _annotate_chunks_batch(self, chunks: list[Chunk], domain: str) -> list[Chunk]:
        """Annotate chunks in parallel using ThreadPoolExecutor.

        Args:
            chunks: List of chunks to annotate.
            domain: Document domain for context.

        Returns:
            Annotated chunks with semantic labels.
        """
        max_workers = min(self.settings.batch_annotation_max_concurrency, len(chunks))
        logger.info(
            "Batch annotation: processing %d chunks with %d concurrent workers",
            len(chunks),
            max_workers,
        )

        system_prompt = self.prompt_manager.get_system_prompt("chunk_annotation")

        def annotate_single(chunk: Chunk) -> Chunk:
            """Annotate a single chunk (thread-safe)."""
            char_limit = self.settings.annotation_char_limit
            user_prompt = self.prompt_manager.get_user_prompt(
                "chunk_annotation",
                chunk_text=chunk.text[:char_limit],
                domain=domain,
            )

            try:
                response = self.client.chat.completions.create(
                    model=self.settings.structure_parser_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )

                content = response.choices[0].message.content
                if content is None:
                    content = "{}"
                data = json.loads(content)

                # Extract annotation data
                label = data.get("label", "Untitled Section")
                topics = data.get("topics", [])
                section_numbers = data.get("section_numbers", [])
                cross_refs = data.get("cross_references", [])
                defined_terms = data.get("defined_terms", [])

                # Build rich semantic label using helper function
                chunk.semantic_label = build_rich_semantic_label(
                    label=label,
                    topics=topics,
                    section_numbers=section_numbers,
                    defined_terms=defined_terms,
                )
                chunk.cross_references = cross_refs
                chunk.defined_terms = defined_terms

            except (json.JSONDecodeError, KeyError) as e:
                logger.error("Failed to annotate chunk %s: %s", chunk.hierarchy_path, e)
                chunk.semantic_label = f"Chunk {chunk.hierarchy_path} (Unlabeled)"
                chunk.cross_references = []
                chunk.defined_terms = []

            return chunk

        # Execute in parallel with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_chunk = {
                executor.submit(annotate_single, chunk): chunk for chunk in chunks
            }

            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_chunk):
                completed += 1
                future.result()  # Ensure the task completed (updates chunk in-place)
                if completed % 5 == 0 or completed == len(chunks):
                    logger.info(
                        "Batch annotation progress: %d/%d", completed, len(chunks)
                    )

        # Log summary
        total_cross_refs = sum(len(c.cross_references) for c in chunks)
        total_defined_terms = sum(len(c.defined_terms) for c in chunks)
        logger.info(
            "Batch annotation complete: %d chunks, %d cross-refs, %d defined terms",
            len(chunks),
            total_cross_refs,
            total_defined_terms,
        )

        return chunks

    def _annotate_chunks_sequential(
        self, chunks: list[Chunk], domain: str
    ) -> list[Chunk]:
        """Annotate chunks sequentially (original implementation).

        Args:
            chunks: List of chunks to annotate.
            domain: Document domain for context.

        Returns:
            Annotated chunks with semantic labels.
        """
        system_prompt = self.prompt_manager.get_system_prompt("chunk_annotation")

        for _, chunk in enumerate(chunks):
            # Format user message
            # Use configurable char limit to capture section numbers at end of chunks
            char_limit = self.settings.annotation_char_limit
            user_prompt = self.prompt_manager.get_user_prompt(
                "chunk_annotation",
                chunk_text=chunk.text[:char_limit],
                domain=domain,
            )

            try:
                response = self.client.chat.completions.create(
                    model=self.settings.structure_parser_model,  # Reuse nano model for cheap labeling
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                )

                content = response.choices[0].message.content
                if content is None:
                    content = "{}"
                data = json.loads(content)
                label = data.get("label", "Untitled Section")
                topics = data.get("topics", [])
                section_numbers = data.get("section_numbers", [])
                cross_refs = data.get("cross_references", [])
                defined_terms = data.get("defined_terms", [])

                # Build rich semantic label using helper function
                # Section numbers enable routing for "What does Section 40 say?" queries
                # Defined terms enable routing for "What is the definition of X?" queries
                chunk.semantic_label = build_rich_semantic_label(
                    label=label,
                    topics=topics,
                    section_numbers=section_numbers,
                    defined_terms=defined_terms,
                )
                chunk.cross_references = cross_refs
                chunk.defined_terms = defined_terms

                # Log with key metadata for debugging
                log_parts = [f"Chunk {chunk.hierarchy_path}: {chunk.semantic_label}"]
                if cross_refs:
                    log_parts.append(f"(Cross-refs: {', '.join(cross_refs[:3])})")
                if defined_terms:
                    log_parts.append(f"(Defines: {', '.join(defined_terms[:3])})")
                logger.info(" ".join(log_parts))

            except (json.JSONDecodeError, KeyError) as e:
                logger.error("Failed to annotate chunk %s: %s", chunk.hierarchy_path, e)
                chunk.semantic_label = f"Chunk {chunk.hierarchy_path} (Unlabeled)"
                chunk.cross_references = []
                chunk.defined_terms = []

        return chunks

    def build_raptor_tree(
        self, base_sections: list[HierarchicalSection], group_size: int = 5
    ) -> list[HierarchicalSection]:
        """
        Builds a hierarchical summarization tree (RAPTOR-style) over base sections.

        Args:
            base_sections: The Level 1 sections (annotated chunks).
            group_size: Number of sections to group into a single summary.

        Returns:
            A list containing all sections (base + generated summary nodes).
        """
        if not base_sections:
            return []

        logger.info(
            "Building RAPTOR tree over %d sections with group size %d",
            len(base_sections),
            group_size,
        )

        all_sections = list(base_sections)
        current_layer = base_sections
        current_level = 1

        while len(current_layer) > 1:
            next_level = current_level + 1
            next_layer = []

            # Group sections in the current layer
            for i in range(0, len(current_layer), group_size):
                group = current_layer[i : i + group_size]
                if not group:
                    continue

                # Summarize the group
                summary_section = self._summarize_group(group, next_level)
                next_layer.append(summary_section)
                all_sections.append(summary_section)

                # Update parent IDs for children to link them to the summary
                for child in group:
                    child.parent_id = summary_section.section_id

            current_layer = next_layer
            current_level = next_level

        logger.info(
            "RAPTOR tree completed. Total sections: %d (Level 1 to Level %d)",
            len(all_sections),
            current_level,
        )
        return all_sections

    def _summarize_group(
        self, group: list[HierarchicalSection], level: int
    ) -> HierarchicalSection:
        """Helper to summarize a group of sections into a single parent section."""
        # Prepare text for summarization
        # Use titles and summaries to build the parent context
        sections_info = []
        for s in group:
            # For Level 1 sections, we use the first part of content
            # For higher level sections, the content IS the summary
            preview = s.content[:1000] if len(s.content) > 1000 else s.content
            sections_info.append(
                f"ID: {s.section_id}\nTitle: {s.section_title}\nContent Preview: {preview}"
            )

        sections_text = "\n\n---\n\n".join(sections_info)

        system_prompt = self.prompt_manager.get_system_prompt("section_summarization")
        user_prompt = self.prompt_manager.get_user_prompt(
            "section_summarization", sections_text=sections_text
        )

        try:
            response = self.client.chat.completions.create(
                model=self.settings.structure_parser_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )

            response_content = response.choices[0].message.content
            if not response_content:
                raise ValueError("Empty response from summarization model")

            data = json.loads(response_content)
            title = data.get("title", f"Summary Layer {level}")
            summary = data.get("summary", "No summary generated")
            section_range = data.get("section_range", "")

            if section_range:
                title = f"{title} ({section_range})"

            # Create Section ID based on children to ensure uniqueness and traceability
            section_id = f"summary_{level}_{group[0].section_id}_{group[-1].section_id}"

            return HierarchicalSection(
                section_id=section_id,
                section_title=title,
                hierarchy_level=level,
                content=summary,
                parent_id=None,
                children_ids=[s.section_id for s in group],
                token_count=count_tokens(summary),
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(
                "Failed to summarize group starting with %s: %s", group[0].section_id, e
            )
            # Fallback section so the tree doesn't break
            return HierarchicalSection(
                section_id=f"summary_fallback_{level}_{group[0].section_id}",
                section_title=f"Summary of {len(group)} sections",
                hierarchy_level=level,
                content="Summary generation failed due to technical error.",
                parent_id=None,
                children_ids=[s.section_id for s in group],
                token_count=10,
            )
