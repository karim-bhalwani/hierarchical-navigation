# Hierarchical Navigation System

A production-ready **Hierarchical Document Intelligence System** implementing the Hierarchical Routing, Scratchpad Tracking, Verification for high-precision document Q&A.

## 🚀 Key Features

- **Zero Data Loss**: Mechanical chunking ensures 100% document coverage with sentence-boundary respect.
- **Local Parsing**: Uses **Microsoft MarkItDown** for 100% local, free, parsing of PDF and DOCX files.
- **Domain Adaptation**: Automatically detects document domain (Legal, Finance, Technical, Compliance, Corporate, HR Policy, Generic) and loads specialized prompts.
- **Precision Routing**: Two-pass routing with scratchpad reasoning and dynamic sub-splitting for sub-chunk-level precision.
- **Verification**: Optional **LLM-as-Judge** (GPT-5-mini) validation for accuracy and citation correctness (enabled by default).
- **Rich Logging**: Stage-based terminal output with timing, model usage, and progress tracking.

## 🏗️ Architecture

```mermaid
graph TD
    DOC[Document PDF/DOCX] --> MARKITDOWN[MarkItDown Parser]
    MARKITDOWN --> RAW[Raw Text]
    RAW --> DOMAIN[Domain Detector]
    RAW --> CHUNKER[Mechanical Chunker]
    
    CHUNKER --> CHUNKS[Level 0 Chunks]
    CHUNKS --> ANNOTATOR[Semantic Annotator]
    ANNOTATOR --> ANNOTATED[Annotated Tree]
    
    USER[User Question] --> ROUTER[Hierarchical Router]
    ROUTER -- Reads --> ANNOTATED
    ROUTER -- Uses --> SCRATCHPAD[Reasoning Scratchpad]
    ROUTER -- Dynamic Split --> SUBCHUNKS[Sub-Chunks]
    
    ROUTER --> SECTIONS[Selected Sections]
    SECTIONS --> GENERATOR[Answer Generator]
    GENERATOR --> ANSWER[Proposed Answer]
    
    ANSWER --> VERIFIER[Verification Service]
    VERIFIER --> RESULT[Verified Answer + Confidence]
```

### Pipeline Stages

1. **Text Extraction**: MarkItDown converts PDF/DOCX to raw text (100% local)
2. **Domain Detection**: GPT-4.1-nano classifies document type
3. **Mechanical Chunking**: Sentence-boundary-respecting splits (~1000 tokens)
4. **Semantic Annotation**: GPT-4.1-nano labels each chunk with ToC-style summaries
5. **Hierarchical Routing**: Two-pass navigation with dynamic sub-splitting
6. **Answer Synthesis**: GPT-4.1 generates citation-backed answers
7. **Verification (Optional)**: GPT-5-mini validates accuracy (LLM-as-Judge)

## 🛠️ Setup

1. **Clone the repository**:

    ```bash
    git clone https://github.com/karim-bhalwani/hierarchical-navigation.git
    cd hierarchical-navigation
    ```

2. **Install dependencies** (using uv recommended):

    ```bash
    # With uv (recommended)
    uv sync
    
    # Or with pip
    pip install .
    ```

3. **Configure Environment**:
    Copy `.env.example` to `.env` and fill in your Azure OpenAI credentials.

    ```env
    AZURE_OPENAI_API_KEY=your_key
    AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
    AZURE_OPENAI_API_VERSION=2024-08-01-preview
    ```

## 🖥️ Usage

Run the Streamlit UI:

```bash
streamlit run app.py
```

1. **Upload** a document (PDF, DOCX, MD, or TXT).
2. Wait for **Parsing**, **Domain Detection**, and **Annotation**.
3. **Ask** a question (e.g., "What are the liability caps?").
4. View the **Answer** with citations and **Verification Result**.

## 🧩 Modules

| Module | Description |
|--------|-------------|
| `hierarchical_navigation.services` | Core services: Orchestrator, Router, Generator, Verifier |
| `hierarchical_navigation.chunking_service` | Mechanical text splitting with sentence boundaries |
| `hierarchical_navigation.annotation_service` | Semantic labeling for chunks |
| `hierarchical_navigation.prompt_manager` | YAML-based prompts with domain hot-swapping |
| `hierarchical_navigation.logging_config` | Rich stage-based terminal logging |
| `hierarchical_navigation.models` | Pydantic data models |
| `hierarchical_navigation.config` | Application settings |
| `hierarchical_navigation.prompts/` | Domain-specific prompt files |
| `app.py` | Streamlit frontend |

## 📂 Project Structure

```text
hierarchical-navigation/
├── README.md                   # Project overview
├── TECH-ARCHITECTURE.md        # Technical architecture details
├── app.py                      # Streamlit UI
├── hierarchical_navigation/    # Core package
│   ├── annotation_service.py   # Chunk labeling
│   ├── chunking_service.py     # Mechanical splitting
│   ├── config.py               # Settings
│   ├── exceptions.py           # Error hierarchy
│   ├── logging_config.py       # Rich logging
│   ├── models.py               # Data models
│   ├── prompt_manager.py       # Prompt loading
│   ├── services.py             # Main services
│   ├── utils.py                # Utilities
│   └── prompts/                # YAML prompts
├── pyproject.toml              # Project metadata and dependencies
├── samples/                    # Sample documents
└── uv.lock                     # Resolved dependency lockfile
```

## 🎯 Supported Domains

The system auto-detects and adapts to:

| Domain | Use Case |
|--------|----------|
| **Legal** | Contracts, merger agreements, legal procedures |
| **Finance** | Financial reports, investment documents |
| **Technical** | API docs, specifications, technical manuals |
| **Compliance** | Regulations, legislative acts, policies |
| **Corporate** | Business documents, annual reports |
| **HR Policy** | Employee handbooks, HR policies |
| **Generic** | Fallback for unclassified documents |

## 🧪 Testing and Quality Assurance

No automated test suite is included in the current repo layout. If you add tests, you can run them with:

```bash
pytest -v
```

Optional static checks:

```bash
mypy hierarchical_navigation/
ruff check hierarchical_navigation/
```

## 🔧 Configuration

Key settings in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `AZURE_OPENAI_ENDPOINT` | Your Azure OpenAI endpoint | Required |
| `AZURE_OPENAI_API_KEY` | Your API key | Required |
| `AZURE_OPENAI_API_VERSION` | API version | `2024-08-01-preview` |
| `ENABLE_DOMAIN_DETECTION` | Toggle domain detection | `True` |

## 🔒 Privacy

- **100% Local Parsing**: MarkItDown processes files locally
- **Stateless Sessions**: No document persistence
- **No Embeddings**: Avoids external vector databases

## 📄 License

MIT License
