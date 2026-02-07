"""Streamlit web application for the Hierarchical Navigation System.

This module provides an interactive web interface for document processing and
question-answering using the Hierarchical Navigation RAG system. Users can
upload documents, which are automatically parsed and analyzed for domain-specific
content, then ask questions that are routed through a hierarchical navigation
system for accurate, citation-backed answers.

Features:
    - Document upload and parsing (PDF, DOCX, MD, TXT)
    - Automatic domain detection and classification
    - Hierarchical question routing and navigation
    - Answer generation with source section references
    - Optional LLM-as-judge answer verification
    - Session state management for multi-turn conversations

The application uses Streamlit for the UI and coordinates with the
HierarchicalNavigationOrchestrator to manage the complete RAG pipeline.

Example:
    Run the Streamlit app from the command line:

    ```bash
    streamlit run app.py
    ```

Notes:
    - Page configuration (st.set_page_config) must be called before any
      other Streamlit commands
    - Orchestrator is cached via @st.cache_resource to avoid reinitializing
      on every app rerun
    - Session state maintains document structure and conversation history
"""

import streamlit as st
import logging


from hierarchical_navigation.config import get_settings
from hierarchical_navigation.prompt_manager import PromptManager
from hierarchical_navigation.services import HierarchicalNavigationOrchestrator
from hierarchical_navigation.logging_config import setup_logging, log_config_summary

# --- Page Config ---
# Must be the very first Streamlit command
st.set_page_config(
    page_title="Hierarchical Navigation System", page_icon="📄", layout="wide"
)

# --- Global Initialization ---
# Initialize rich logging to console
setup_logging(level="INFO", rich_output=True)
logger = logging.getLogger(__name__)
logger.info("🚀 Web App Session Heartbeat - Logging Active")

# --- Resource Initialization ---


@st.cache_resource
def get_orchestrator():
    """Initializes the RAG components.

    Cached to avoid reloading prompts on every rerun.

    Returns:
        HierarchicalNavigationOrchestrator: The initialized orchestrator instance.
    """
    settings = get_settings()

    # Log configuration summary to terminal
    log_config_summary(settings)

    # Assume prompts dir is relative to package (simplification for demo)
    # Ideally config.py or prompt_manager handles this resolution robustly
    pm = PromptManager()
    return HierarchicalNavigationOrchestrator(settings, prompt_manager=pm)


try:
    orchestrator = get_orchestrator()
except (ValueError, ImportError, RuntimeError) as e:
    st.error(f"Failed to initialize system: {e}")
    st.stop()

# Session State
# Initialize persistent session variables to track document processing state
# and conversation history across Streamlit reruns
if "document_structure" not in st.session_state:
    st.session_state.document_structure = None
if "current_answer" not in st.session_state:
    st.session_state.current_answer = None
if "current_verification" not in st.session_state:
    st.session_state.current_verification = None
if "detected_domain" not in st.session_state:
    st.session_state.detected_domain = None
if "domain_confidence" not in st.session_state:
    st.session_state.domain_confidence = None

# --- Sidebar ---

with st.sidebar:
    st.title("📄 Hierarchical Navigation")

    uploaded_file = st.file_uploader(
        "Upload Document", type=["pdf", "docx", "md", "txt"]
    )

    if uploaded_file and st.button("Parse Document"):
        with st.spinner("Parsing and Analyzing Domain..."):
            try:
                # Read bytes
                file_bytes = uploaded_file.getvalue()
                filename = uploaded_file.name

                # Process
                doc_struct = orchestrator.process_document(file_bytes, filename)

                # Update State
                st.session_state.document_structure = doc_struct
                st.session_state.detected_domain = doc_struct.detected_domain
                st.session_state.domain_confidence = doc_struct.domain_confidence

                st.success(f"Parsed {len(doc_struct.sections)} sections!")

            except (ValueError, IOError, RuntimeError) as e:
                st.error(f"Error parsing document: {e}")

    # Domain Display
    if st.session_state.detected_domain:
        st.markdown("---")
        domain = st.session_state.detected_domain
        domain_display = domain.replace("_", " ").title()
        conf = st.session_state.domain_confidence

        # Color coding for visual distinction of domain types
        # Maps domain categories to Streamlit color themes
        DOMAIN_COLORS = {
            "legal": "blue",
            "finance": "gold",
            "technical": "green",
            "compliance": "orange",
            "corporate": "violet",
            "hr_policy": "pink",
        }
        color = DOMAIN_COLORS.get(domain.lower(), "gray")

        st.markdown(f"**Detected Domain:** :{color}[{domain_display}]")
        st.caption(f"Confidence: {conf}")

    st.markdown("---")
    enable_verification = st.checkbox("Enable Verification", value=True)

    # Clear all session state and orchestrator cache to start fresh
    # Useful for processing a new document or troubleshooting issues
    if st.button("Reset Session"):
        st.session_state.document_structure = None
        st.session_state.detected_domain = None
        st.session_state.current_answer = None
        st.session_state.current_verification = None
        orchestrator.clear_cache()
        st.rerun()

# --- Main Area ---

if not st.session_state.document_structure:
    st.info("Please upload and parse a document to start.")
else:
    question = st.text_input("Ask a question about the document:")

    if st.button("Get Answer") and question:
        with st.spinner("Routing, Generating, and Verifying..."):
            try:
                answer, verification = orchestrator.answer_question(
                    question, verify=enable_verification
                )
                st.session_state.current_answer = answer
                st.session_state.current_verification = verification
            except (ValueError, RuntimeError) as e:
                st.error(f"Failed to generate answer: {e}")

    # Display Results
    if st.session_state.current_answer:
        ans = st.session_state.current_answer

        st.markdown("### Answer")
        st.markdown(ans.text)

        # Note: Source sections are shown in the verification panel below for user verification

        # Verification Display
        if st.session_state.current_verification:
            ver = st.session_state.current_verification
            st.markdown("---")

            # Get compound verdict combining accuracy and confidence
            # This provides a single, user-friendly status indicator
            verdict_text, emoji, color = ver.display_verdict

            # Header with unified status indicator
            cols = st.columns([1, 4])
            with cols[0]:
                if color == "green":
                    st.success(f"{emoji} {verdict_text}")
                elif color == "red":
                    st.error(f"{emoji} {verdict_text}")
                else:  # orange
                    st.warning(f"{emoji} {verdict_text}")

            with cols[1]:
                # Show raw confidence as secondary info for transparency
                st.caption(f"Judge confidence: {ver.confidence}")

            # Explanation in a nice card-like container
            st.markdown("#### Judge's Explanation")
            st.info(ver.explanation)

            # Cited Paragraphs Expander (Prototype Style)
            if ver.source_sections:
                with st.expander("🔍 View Cited Paragraphs"):
                    st.markdown(
                        "These are the specific paragraphs the judge used to verify the answer:"
                    )
                    for i, section in enumerate(ver.source_sections):
                        st.markdown(
                            f"**PARAGRAPH {i + 1} (ID: `{section.section_id}`)**"
                        )
                        st.caption(f"Source: {section.section_title}")
                        st.code(section.content, language=None)
                        st.markdown("---")
