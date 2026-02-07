"""Utility functions for the Hierarchical Navigation system.

This module provides common utilities for text processing, token counting,
markdown parsing, and table of contents generation.

Functions:
    count_tokens: Count tokens in text using tiktoken.
    extract_markdown_headers: Parse markdown headers from text.
    generate_table_of_contents: Generate TOC from hierarchical sections.
    clean_markdown: Clean and normalize markdown text.

Example:
    >>> from hierarchical_navigation.utils import count_tokens, clean_markdown
    >>> tokens = count_tokens("Hello, world!")
    >>> cleaned = clean_markdown("Text\n\n\n\nMore text")
"""

import logging
import re

import tiktoken

from hierarchical_navigation.models import HierarchicalSection

logger = logging.getLogger(__name__)


def count_tokens(text: str, model: str = "gpt-4.1-mini") -> int:
    """Count the number of tokens in a text string.

    Uses tiktoken to accurately count tokens for a given model's tokenizer.
    Falls back to cl100k_base encoding if the model is not recognized.

    Args:
        text: The input text string to tokenize.
        model: The model name to target encoding for. Defaults to
            "gpt-4.1-mini" which uses o200k_base encoding.

    Returns:
        The number of tokens in the text.

    Example:
        >>> count_tokens("Hello, world!")
        4
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        logger.warning("Model %s not found, defaulting to cl100k_base", model)
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


def extract_markdown_headers(markdown: str) -> list[tuple[int, str]]:
    """Extract markdown headers (level, title) from text.

    Parses standard markdown header syntax (# Title, ## Subtitle, etc.)
    and returns a list of tuples containing the header level and title.

    Args:
        markdown: The markdown text to parse.

    Returns:
        List of tuples where each tuple contains:
            - level (int): Header level (1 for #, 2 for ##, 3 for ###)
            - title (str): The header text without the # prefix

    Example:
        >>> headers = extract_markdown_headers("# Title\n## Subtitle")
        >>> print(headers)
        [(1, 'Title'), (2, 'Subtitle')]
    """
    headers = []
    # Match #, ##, ### followed by space and text
    pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    for match in pattern.finditer(markdown):
        level = len(match.group(1))
        title = match.group(2).strip()
        headers.append((level, title))

    return headers


def generate_table_of_contents(sections: list[HierarchicalSection]) -> str:
    """Generate a readable markdown Table of Contents from hierarchical sections.

    Creates a nested bullet-point list representing the document structure,
    with indentation based on hierarchy level.

    Args:
        sections: List of HierarchicalSection objects to include in the TOC.

    Returns:
        Markdown-formatted string of the TOC with proper indentation.

    Example:
        >>> toc = generate_table_of_contents(sections)
        >>> print(toc)
        - **chunk_0**: Introduction
          - **chunk_1**: Background
    """
    toc_lines = []
    for section in sections:
        indent = "  " * (section.hierarchy_level - 1)
        toc_lines.append(f"{indent}- **{section.section_id}**: {section.section_title}")

    return "\n".join(toc_lines)


def clean_markdown(text: str) -> str:
    """Clean markdown text by removing artifacts and normalizing whitespace.

    Removes image tags and collapses excessive newlines to improve
    text quality before processing.

    Args:
        text: Raw markdown text containing potential artifacts.

    Returns:
        Cleaned text with images removed and whitespace normalized.

    Example:
        >>> clean_markdown("Text\n\n\n\nMore text")
        'Text\n\nMore text'
    """
    # Remove image tags ![alt](url)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Remove excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
