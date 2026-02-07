"""Chunking service for document segmentation.

This module provides mechanical text chunking using token-based splitting
with sentence boundary preservation. It supports both fixed and adaptive
chunking strategies based on document size.

Classes:
    Chunk: Data model representing a text chunk with metadata.
    RecursiveChunkingService: Service for splitting documents into chunks.

Functions:
    calculate_adaptive_chunk_size: Determine optimal chunk parameters.

Example:
    >>> from hierarchical_navigation.chunking_service import RecursiveChunkingService
    >>> service = RecursiveChunkingService()
    >>> chunks = service.split_document(text, target_chunks=20)
"""

import logging
import math

import tiktoken
from nltk.tokenize import sent_tokenize
from pydantic import BaseModel

# Configure logger
logger = logging.getLogger(__name__)


class Chunk(BaseModel):
    """A chunk of text extracted from a document.

    Represents a segment of document text with associated metadata for
    hierarchical processing. Chunks are the fundamental unit of the
    RAG system's document representation.

    Attributes:
        id: Unique integer identifier for the chunk within its level.
        text: The actual text content of the chunk.
        hierarchy_path: Hierarchical path identifier (e.g., "0", "0.1", "0.1.2").
        token_count: Number of tokens in the chunk's text.
        semantic_label: Optional LLM-generated label describing content
            (e.g., "Risk Factors", "Definitions").
        level: Hierarchy level where 0 is root level.
        cross_references: References to other document sections detected
            in this chunk (e.g., ["Section 7.2", "Article 5"]).
        defined_terms: Terms defined within this chunk
            (e.g., ["Entity", "Affiliate", "Control"]).

    Example:
        >>> chunk = Chunk(
        ...     id=0,
        ...     text="Sample content",
        ...     hierarchy_path="0",
        ...     token_count=5,
        ... )
    """

    id: int
    text: str
    hierarchy_path: str
    token_count: int
    semantic_label: str | None = None
    level: int = 0
    cross_references: list[str] = []
    defined_terms: list[str] = []


def calculate_adaptive_chunk_size(
    total_tokens: int,
    small_threshold: int = 3000,
    medium_threshold: int = 20000,
    large_threshold: int = 100000,
    chunk_size_small: int = 0,
    chunk_size_medium: int = 500,
    chunk_size_large: int = 800,
    chunk_size_xlarge: int = 1000,
) -> tuple[int, int, str]:
    """Calculate optimal chunking parameters based on document size.

    Implements tiered chunking strategy that adjusts chunk size based on
    total document length. Smaller documents get fewer, larger chunks
    while larger documents get more granular chunking.

    Tiers:
        - small (<3k tokens): No chunking, single section
        - medium (3k-20k tokens): 500 token chunks
        - large (20k-100k tokens): 800 token chunks
        - xlarge (>100k tokens): 1000 token chunks

    Args:
        total_tokens: Total token count of the document.
        small_threshold: Token count below which no chunking occurs.
        medium_threshold: Token count threshold for medium tier.
        large_threshold: Token count threshold for large tier.
        chunk_size_small: Chunk size for small docs (0 = no chunking).
        chunk_size_medium: Chunk size for medium docs.
        chunk_size_large: Chunk size for large docs.
        chunk_size_xlarge: Chunk size for very large docs.

    Returns:
        A tuple of (min_tokens_per_chunk, target_chunks, tier_name).

    Example:
        >>> min_tokens, target, tier = calculate_adaptive_chunk_size(50000)
        >>> print(tier)  # 'large'
        >>> print(min_tokens)  # 800
    """
    if total_tokens < small_threshold:
        # Very small document - don't chunk, use as single section
        return chunk_size_small, 1, "small"
    elif total_tokens < medium_threshold:
        # Medium document - precise 500 token chunks
        target = max(5, total_tokens // chunk_size_medium)
        return chunk_size_medium, target, "medium"
    elif total_tokens < large_threshold:
        # Large document - balanced 800 token chunks
        target = max(10, total_tokens // chunk_size_large)
        return chunk_size_large, target, "large"
    else:
        # Very large document - 1000 token chunks with subsplitting
        target = max(20, total_tokens // chunk_size_xlarge)
        return chunk_size_xlarge, target, "xlarge"


class RecursiveChunkingService:
    """Service to mechanically split documents into a recursive tree structure.

    This service treats the document as a flat sequence that can be mathematically
    partitioned ensuring 100% coverage without relying on brittle regex headers.
    It uses sentence boundaries to create semantically coherent chunks.

    The chunking algorithm:
        1. Tokenizes the full document text
        2. Splits into sentences using NLTK
        3. Accumulates sentences until target token size is reached
        4. Creates chunks at sentence boundaries

    Attributes:
        tokenizer: The tiktoken encoding instance for token counting.

    Example:
        >>> service = RecursiveChunkingService()
        >>> chunks = service.split_document(text, target_chunks=20)
        >>> for chunk in chunks:
        ...     print(f"Chunk {chunk.id}: {chunk.token_count} tokens")
    """

    def __init__(self, tokenizer_name: str = "o200k_base"):
        """
        Initialize the chunking service.

        Args:
            tokenizer_name: Name of the tiktoken encoding to use (default: o200k_base).
        """
        self.tokenizer = tiktoken.get_encoding(tokenizer_name)

    def split_document(
        self, text: str, target_chunks: int = 20, min_tokens_per_chunk: int = 500
    ) -> list[Chunk]:
        """Splits a document into a flat list of Level 0 chunks.

        This breaks the text into approximately equal-sized chunks based on token count,
        respecting sentence boundaries.

        Args:
            text: The full text content.
            target_chunks: Desired number of top-level chunks.
            min_tokens_per_chunk: precise minimum token count to avoid tiny chunks.

        Returns:
            A list of mechanical text chunks.
        """
        # Calculate ideal token size
        total_tokens = len(self.tokenizer.encode(text))

        # If document is small, just return one chunk
        if total_tokens < min_tokens_per_chunk * 2:
            return [
                Chunk(
                    id=0,
                    text=text,
                    hierarchy_path="0",
                    token_count=total_tokens,
                    level=0,
                )
            ]

        # Strategy:
        # 1. Split into sentences
        # 2. Accumulate sentences until we reach target size
        # 3. Target size = total_tokens / target_chunks

        target_token_size = max(
            min_tokens_per_chunk, math.ceil(total_tokens / target_chunks)
        )

        logger.info(
            "Splitting doc of %d tokens into ~%d chunks (target size: %d)",
            total_tokens,
            target_chunks,
            target_token_size,
        )

        sentences = sent_tokenize(text)
        chunks = []
        current_chunk_sentences: list[str] = []
        current_chunk_tokens = 0
        chunk_id = 0

        for sentence in sentences:
            sent_tokens = len(self.tokenizer.encode(sentence))

            # Check if adding this sentence exceeds target size significantly
            # Allow up to 1.2x target size to complete sentence boundaries naturally
            # unless we've already met minimum chunk size threshold
            if (current_chunk_tokens + sent_tokens > target_token_size) and (
                current_chunk_tokens >= min_tokens_per_chunk
            ):
                # Finalize current chunk at a natural sentence boundary
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=chunk_text,
                        hierarchy_path=str(chunk_id),
                        token_count=current_chunk_tokens,
                        level=0,
                    )
                )

                # Reset accumulator for next chunk
                chunk_id += 1
                current_chunk_sentences = [sentence]
                current_chunk_tokens = sent_tokens
            else:
                # Continue accumulating sentences in current chunk
                current_chunk_sentences.append(sentence)
                current_chunk_tokens += sent_tokens

        # Final chunk - add any remaining sentences that didn't complete a full chunk
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    hierarchy_path=str(chunk_id),
                    token_count=current_chunk_tokens,
                    level=0,
                )
            )

        logger.info("Created %d chunks", len(chunks))
        return chunks

    def sub_split_chunk(
        self, chunk: Chunk, target_subchunks: int = 5, min_tokens: int = 200
    ) -> list[Chunk]:
        """Split a single chunk into smaller sub-chunks for deeper navigation.

        Used during hierarchical routing when the router needs finer-grained
        access to content within a parent chunk. Creates Level n+1 chunks
        from a Level n parent.

        Args:
            chunk: The parent chunk to split.
            target_subchunks: Desired number of sub-chunks to create.
            min_tokens: Minimum tokens per sub-chunk to prevent tiny fragments.

        Returns:
            List of child Chunk objects with updated hierarchy paths
            (e.g., "0.0", "0.1", "0.2" for parent "0").

        Example:
            >>> sub_chunks = service.sub_split_chunk(parent_chunk, target_subchunks=4)
            >>> print([c.hierarchy_path for c in sub_chunks])
            ['0.0', '0.1', '0.2', '0.3']
        """
        logger.info(
            "Sub-splitting chunk %s (%d tokens)",
            chunk.hierarchy_path,
            chunk.token_count,
        )

        # Reuse logic but on smaller scale
        raw_subchunks = self.split_document(
            chunk.text, target_chunks=target_subchunks, min_tokens_per_chunk=min_tokens
        )

        # Remap IDs to hierarchy
        final_subchunks = []
        for i, sub in enumerate(raw_subchunks):
            # The sub-chunk ID is relative to parent path
            new_path = f"{chunk.hierarchy_path}.{i}"
            sub.id = i  # ID is local to the list at this level, but path is global
            sub.hierarchy_path = new_path
            sub.level = chunk.level + 1
            final_subchunks.append(sub)

        return final_subchunks
