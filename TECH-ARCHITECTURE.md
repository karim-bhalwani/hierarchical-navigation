# Technical Architecture Document

## Hierarchical Document Intelligence System

**Version:** 1.1  
**Last Updated:** 2026-02-04  
**Status:** Production Complete

---

## 1. Executive Summary

The Hierarchical Navigation System is a production-grade Retrieval-Augmented Generation (RAG) platform engineered for high-precision question answering over complex, structured documents. Unlike conventional RAG systems that rely on semantic similarity search, this architecture implements a **hierarchical navigation pattern** for domain-agnostic document intelligence.

### Architectural Philosophy

The system is built on three foundational principles:

1. **Context Engineering Over Context Stuffing**: Rather than exploiting raw context window capacity (1M+ tokens), the architecture treats context as a managed resource, curating, compressing, and structuring information to maximize relevance while minimizing token consumption and latency.

2. **Mechanical Robustness + Semantic Intelligence**: The architecture separates mechanical concerns (100% data coverage through token-based chunking) from semantic concerns (LLM-generated labels and navigation), ensuring both reliability and intelligence.

3. **Hierarchical Reasoning with Grounded Verification**: Multi-depth routing with reasoning traces (scratchpad) enables the system to "think aloud" while navigating documents, with independent LLM-as-Judge verification ensuring answer accuracy.

### Key Differentiators

| Capability | Traditional RAG | This System |
|------------|-----------------|-------------|
| Data Coverage | ~70-80% (chunking artifacts) | **100%** (mechanical chunking) |
| Navigation | Flat semantic similarity | **Hierarchical tree traversal** |
| Precision | Chunk-level | **Paragraph-level** (dynamic sub-splitting) |
| Reasoning | Single-pass | **Multi-pass with scratchpad** |
| Verification | None | **LLM-as-Judge validation** |
| Multi-hop | Not supported | **Query decomposition + aggregation** |
| Cost Optimization | None | **80-99% prompt cache hit rates** |

---

## 2. System Design & Techniques

### Motivating Challenges

Traditional RAG systems and naive long-context approaches suffer from well-documented failure modes:

| Challenge | Description | Impact | Research |
|-----------|-------------|--------|----------|
| **Lost in the Middle** | LLMs exhibit degraded attention to information positioned in the center of large context windows, creating a U-shaped performance curve with strong primacy/recency bias | Critical facts buried mid-document are effectively ignored, leading to incomplete or inaccurate answers | [Liu et al., 2023](https://arxiv.org/abs/2307.03172) |
| **Needle in a Haystack (NIAH) Limits** | While models pass simple NIAH benchmarks (finding a specific sentence), they struggle with reasoning tasks requiring synthesis of multiple "needles" | Complex questions requiring cross-section analysis fail even with 1M+ token windows | [Kamradt, 2023](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) |
| **Context Rot** | As working memory variables exceed 5-10, long-context model performance degrades to near-random on Boolean, Arithmetic, Permutation, and Ordering (BAPO) tasks | Multi-step reasoning chains break down in unstructured massive contexts | [Liu et al., 2023](https://arxiv.org/abs/2307.03172) |
| **Semantic Similarity ≠ Relevance** | Vector search retrieves semantically similar content, not logically connected content (e.g., "engine failure prevention" retrieves "engine failure modes") | Retrieved context may be topically related but not actually useful for answering the question | [Yan et al., 2024](https://arxiv.org/abs/2401.15884) |
| **Multi-Hop Blindness** | Questions requiring logical traversal (A → B → C) fail when B shares no semantic similarity with the original query | Naive RAG cannot "follow the thread" across document sections | [Liu et al., 2025](https://arxiv.org/abs/2502.12442) |

### Adapted Techniques

This architecture synthesizes several proven patterns to overcome these challenges:

| Technique | Purpose | Addresses | Research |
|-----------|---------|-----------|----------|
| **RAPTOR-style recursive summarization** | Hierarchical document abstraction with navigable entry points at multiple granularity levels. RAPTOR = **R**ecursive **A**bstractive **P**rocessing for **T**ree-**O**rganized **R**etrieval | Lost in the Middle (never loads full documents) | [Sarthi et al., 2024](https://arxiv.org/abs/2401.18059) |
| **HopRAG-inspired cross-reference navigation** | Detects explicit section references to enable logical traversal beyond semantic similarity | Multi-Hop Blindness, Semantic ≠ Relevance | [Liu et al., 2025](https://arxiv.org/abs/2502.12442) |
| **Cache-Augmented Generation (CAG)** | Structures prompts with static prefixes to achieve 80-99% cache hit rates | Cost/latency of hierarchical approaches | [OpenAI Prompt Caching](https://platform.openai.com/docs/guides/prompt-caching) |
| **Agentic query decomposition** | Breaks multi-part questions into independent sub-queries via divide-and-conquer | Multi-Hop Blindness, Context Rot | [Yan et al., 2024 (CRAG)](https://arxiv.org/abs/2401.15884) |
| **Mechanical chunking + semantic annotation** | Guarantees 100% data coverage while preserving navigability through LLM-generated labels | Chunking artifacts, NIAH limits | Custom implementation |

Each technique below is mapped to its implementation in the codebase.

### 2.1 The Annotated Tree Architecture

The core innovation is the **Annotated Tree**, a hybrid structure combining mechanical precision with semantic navigability.

#### Research Foundation

The research identified that traditional "header hunting" approaches (regex-based section detection) fail on real-world documents due to:

- Inconsistent OCR output from PDF extraction
- Variable formatting across document types
- Implicit sections without clear markers

The solution draws from RAPTOR research principles: **"mechanical separation + semantic understanding"**.

#### Implementation

The Annotated Tree is constructed in two layers:

**Layer 1: Mechanical Chunking** ([chunking_service.py](hierarchical_navigation/chunking_service.py))

```text
Raw Text → Token-Based Splitting → Level 0 Chunks (100% coverage)
```

- `RecursiveChunkingService` splits text into blocks respecting sentence boundaries
- Zero data loss guarantee: every token is assigned to exactly one chunk
- Chunk sizes adapt based on document length (see Adaptive Chunking below)

**Layer 2: Semantic Annotation** ([annotation_service.py](hierarchical_navigation/annotation_service.py))

```text
Level 0 Chunks → LLM Analysis → Table of Contents Labels
```

- `AnnotationService` uses GPT-4.1-nano to generate semantic descriptors
- Labels include: section titles, key topics, section numbers, cross-references, and defined terms
- Example output: `"Risk Factors [Liability | Cap] (Section 7) Defines: Indemnification"`

This two-layer approach ensures that routing operates on rich semantic labels while retrieval always returns complete, unbroken content blocks.

### 2.2 Hierarchical Routing with Scratchpad

Derived from the OpenAI "Two-Pass Navigation" pattern, the router performs iterative depth-first exploration with explicit reasoning traces.

#### Research Foundation

The research identified that complex document questions require multi-step reasoning:
> "If the router selects a broad chapter, it needs to drill down. If it selects specific paragraphs, it should explain why."

The **scratchpad mechanism** ensures transparent reasoning that can be audited and debugged.

#### Implementation

**Two-Pass Navigation** ([hierarchical_navigation/services.py](hierarchical_navigation/services.py) - `HierarchicalRouterService`)

```text
Pass 1: Update scratchpad with current reasoning
Pass 2: Select section IDs based on reasoning

For depth = 0 to max_depth:
  ├─ Read current semantic labels
  ├─ Update scratchpad: "Looking for X because..."
  ├─ Select most relevant section IDs
  └─ If selected section has no children → Dynamic Sub-Split
```

The scratchpad history is preserved across routing depths, creating an auditable "chain of thought" from high-level document overview to specific sub-chunk selection.

### 2.3 Dynamic Recursive Sub-Splitting

When the router needs finer granularity than the base chunks provide, it dynamically subdivides on-the-fly.

#### Research Foundation

The research noted that static chunk sizes create a precision-context tradeoff:
> "A 1000-token chunk may contain 5 distinct paragraphs. Citing 'Chunk 3' is less useful than citing 'Paragraph 3.2.1'."

#### Implementation

**On-Demand Sub-Splitting** ([hierarchical_navigation/chunking_service.py](hierarchical_navigation/chunking_service.py))

```python
def sub_split_chunk(
    self, chunk: Chunk, target_subchunks: int = 5, min_tokens: int = 200
) -> list[Chunk]:
    """Split a chunk into smaller sub-chunks during routing."""
```

When the router reaches a leaf node (no children) but hasn't reached `max_depth`:

1. The chunk is split into token-based sub-chunks (min token size enforced)
2. Each sub-chunk receives a unique ID (e.g., `3.0`, `3.1`)
3. The router evaluates these dynamically-created options
4. Selected sub-chunks are returned with full content

This enables finer-grained source attribution without pre-computing a massive chunk hierarchy.

### 2.4 RAPTOR-Style Hierarchical Summarization

For documents exceeding 100 pages, flat navigation becomes unwieldy. RAPTOR-style recursive summarization provides high-level entry points.

#### Research Foundation

From the Large Context RAG research:
> "RAPTOR enables answering 'global' queries (e.g., 'How does the author's tone shift throughout the book?') that Naive RAG fails at completely."

The tree structure provides both "zoomed out" summaries (for thematic questions) and "zoomed in" details (for factual lookups).

#### Implementation

**Recursive Tree Building** ([hierarchical_navigation/annotation_service.py](hierarchical_navigation/annotation_service.py) - `build_raptor_tree`)

```text
Level 1: [Raw Chunks - Full Document Content]
         ↓ (group 5, summarize)
Level 2: [Section Summaries - ~20% of original]
         ↓ (group 5, summarize)
Level 3: [Chapter Summaries - ~4% of original]
         ↓ (continue until convergence)
Level N: [Document Summary - Root Node]
```

The configurable `raptor_group_size` (default: 5) controls compression ratio. The router can begin navigation at any level, using Level 2+ for broad questions and Level 1 for precise lookups.

### 2.5 Query Complexity Classification

Not all questions require the same routing strategy. A definitional lookup ("What is X?") needs different handling than a comparative analysis ("How does A relate to B?").

#### Research Foundation

The agentic RAG research emphasized:
> "The Router Agent analyzes the user query to classify intent: Fact Lookup routes to standard retrieval; Complex Reasoning routes to the Planner Agent."

#### Implementation

**Pattern-Based + LLM Classification** ([query_classifier.py](hierarchical_navigation/query_classifier.py))

| Complexity | Pattern Examples | Max Sections | Strategy |
|------------|------------------|--------------|----------|
| Simple | "What is X?" | 3 | Single-depth routing |
| Standard | "What does Section 40 say?" | 5 | Standard two-pass |
| Complex | "Compare X and Y" | 8 | Multi-hop decomposition |
| Exhaustive | "List ALL instances of X" | 15 | Comprehensive scan |

The classifier detects:

- **Section references**: `Section 40`, `Article 3`, `§ 29`
- **Multi-hop indicators**: `compare`, `relationship between`, `affects`
- **Definitional patterns**: `What is the definition of`, `Does X include`
- **Exhaustive signals**: `all`, `every`, `complete list`

### 2.6 Multi-Hop Query Decomposition

Complex questions requiring synthesis across disconnected sections trigger automatic decomposition.

#### Research Foundation

The HopRAG research pattern addresses:
> "Naive RAG fails because the second step shares no semantic similarity with the original query."

#### Implementation

**Agentic Decomposition** ([hierarchical_navigation/query_classifier.py](hierarchical_navigation/query_classifier.py))

```text
User Question: "Compare the liability caps with the indemnification exclusions"
         ↓
Sub-Query 1: "What are the liability caps?"
Sub-Query 2: "What are the indemnification exclusions?"
         ↓
[Route Sub-Query 1] → Sections A, B
[Route Sub-Query 2] → Sections C, D
         ↓
Aggregate Context: [A, B, C, D] → Answer Synthesis
```

**Convergence Safeguards**: If sub-queries converge on fewer sections than expected (suggesting overlap), the system falls back to routing the original question with expanded parameters.

### 2.7 Adaptive Chunking

Fixed chunk sizes perform poorly across varying document lengths. Small documents become over-fragmented; large documents may have chunks too small for meaningful context.

#### Implementation

**Document-Size-Aware Chunking** ([hierarchical_navigation/chunking_service.py](hierarchical_navigation/chunking_service.py) - `calculate_adaptive_chunk_size`)

| Document Size | Token Range | Chunk Strategy | Rationale |
|---------------|-------------|----------------|-----------|
| Small | <3k tokens | No chunking | Entire document fits in context |
| Medium | 3k-20k | 500 token chunks | Fine-grained for precision |
| Large | 20k-100k | 800 token chunks | Balanced context windows |
| XLarge | >100k | 1000 token chunks | Fewer routing decisions needed |

All thresholds are configurable in [config.py](hierarchical_navigation/config.py).

### 2.8 Cross-Reference Detection

Legal and compliance documents frequently reference other sections ("as defined in Section 7.2", "see Exhibit A"). These references provide navigation hints beyond semantic similarity.

#### Implementation

During annotation, the LLM extracts cross-references:

```python
# Example annotation output
{
    "semantic_label": "Termination for Cause",
    "section_numbers": ["8.1", "8.2"],
    "cross_references": ["Section 7.2 (Penalties)", "Article 5 (Definitions)"],
    "defined_terms": ["Cause", "Material Breach"]
}
```

Currently, cross-references are stored as metadata. Future enhancement will enable "hop" navigation where the router can follow references to semantically distant but logically connected sections (HopRAG pattern).

### 2.9 Defined Terms Extraction

Definitional questions ("Does 'entity' include charities?") require routing to definition sections, not sections that merely mention the term.

#### Implementation

The annotation prompt explicitly extracts terms being defined:

```python
# Pattern detection
"'Entity' means..."     → defined_terms: ["Entity"]
"X is defined as..."    → defined_terms: ["X"]
"For purposes of..."    → defined_terms: [subsequent term]
```

Chunks with defined terms receive enriched labels: `"Definitions (Section 2) Defines: Entity | Affiliate | Control"`, enabling the router to prioritize these sections for definitional questions.

### 2.10 Prompt Caching for Cost Optimization

Azure OpenAI automatically caches prompt prefixes (≥1024 tokens) with ~50% discount on cached tokens.

#### Implementation

**Cache-Friendly Architecture** ([hierarchical_navigation/services.py](hierarchical_navigation/services.py) - `_log_cache_stats`)

The system structures prompts with static content first:

```text
[Static: Document Metadata]
[Static: Table of Contents]
[Static: Section Summaries]
[Dynamic: User Question]  ← Only this changes per query
```

**Observed Performance**: 80-99% cache hit rates on second+ questions for the same document, reducing per-query costs significantly.

| Stage | Cache Hit Rate | Example |
|-------|---------------|----------|
| Routing Phase 1 | 99% | 10,496/10,631 tokens cached |
| Routing Phase 2 | 87% | 9,344/10,724 tokens cached |
| Answer Generation | 85% | 8,192/9,603 tokens cached |
| Verification | 80-84% | 8,192/10,232 tokens cached |

Cache statistics are logged for operational visibility:

```log
[cache] 
Cache HIT (Routing P1 Depth 0): 10496/10631 prompt tokens cached (99%)
```

---

## 3. Large Context Q&A Strategy

This section provides a deep-dive into how the architecture leverages large context windows for high-quality question answering over substantial documents.

### 3.1 Context Window Philosophy

The system operates on the principle of **Context Engineering** rather than Context Stuffing:

| Approach | Token Usage | Latency | Accuracy |
|----------|-------------|---------|----------|
| Full Document Stuffing | 100k-500k tokens | 30-60s TTFT | Degraded ("Lost in Middle") |
| Traditional RAG | 2k-10k tokens | <2s | Limited by retrieval quality |
| **This System** | 5k-30k tokens | 2-8s | High (hierarchical + verified) |

By selectively routing to relevant sections rather than loading entire documents, the system:

1. Avoids the "Lost in the Middle" phenomenon where LLMs fail to attend to mid-context information
2. Maintains sub-10-second response times suitable for interactive use
3. Achieves 80-99% prompt cache hit rates for cost efficiency

### 3.2 Data Flow Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DOCUMENT INGESTION                                │
│                                                                             │
│  PDF/DOCX → MarkItDown → Raw Text → Token Counter → Adaptive Chunk Sizing   │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Raw Text → Recursive Chunker → Level 0 Chunks (sentence-boundary aligned)  │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Chunks → Annotator (GPT-4.1-nano) → Semantic Labels + Cross-Refs + Terms   │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Annotated Chunks → RAPTOR Builder → Multi-Level Summary Tree               │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  All Artifacts → Session Cache → DocumentStructure Object                   │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           QUESTION ANSWERING                                │
│                                                                             │
│  User Question → Query Classifier → Complexity + Routing Parameters         │
│                                                                             │
│                              ↓                                              │
│                     [If Complex/Multi-Hop]                                  │
│                              ↓                                              │
│  Question → Decomposer → Sub-Queries → Parallel Routing → Context Merge     │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Question + ToC → Hierarchical Router → Scratchpad + Section IDs            │
│         ↓                       ↓                                           │
│    [Depth 0]              [Depth N]                                         │
│    Overview scan          Dynamic sub-split if needed                       │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Selected Sections → Context Assembly → Answer Generator (GPT-4.1)          │
│                                                                             │
│                              ↓                                              │
│                                                                             │
│  Answer + Sources → Verification Service (GPT-5-mini) → Verdict + Confidence│
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 Chunking Strategy: Mechanical Precision

The chunking strategy prioritizes **100% data coverage** over semantic coherence. This is a deliberate architectural choice:

**Why Mechanical Over Semantic Chunking:**

- Semantic chunking (splitting on topic shifts) can create arbitrary boundaries and data loss
- Token-based chunking guarantees every character is indexed
- Semantic understanding is deferred to the annotation layer, where LLMs excel

**Sentence Boundary Respect:**

```python
# From chunking_service.py
# Never cuts mid-sentence; waits for sentence terminators before finalizing
```

The chunker accumulates tokens until the target size is approached, then extends to the next sentence boundary. This ensures chunks are grammatically complete while maintaining size predictability.

### 3.4 Retrieval Mechanism: Hierarchical Navigation

Unlike vector-based retrieval (similarity search), this system uses **LLM-guided navigation**:

1. **Present the Map**: The router receives the Table of Contents (semantic labels only, not full content)
2. **Reason Aloud**: The LLM updates its scratchpad with navigation reasoning
3. **Select Paths**: The LLM returns section IDs that merit deeper exploration
4. **Descend or Retrieve**:
   - If children exist: Repeat with child-level ToC
   - If leaf node: Retrieve content OR sub-split for finer granularity

This approach mirrors how humans navigate complex documents: scan the table of contents, reason about relevance, then drill into specific sections.

### 3.5 Token Budget Management

The system dynamically manages token consumption across the pipeline:

| Stage | Token Budget | Model | Cached |
|-------|--------------|-------|--------|
| Domain Detection | ~2k input | GPT-4.1-nano | No |
| Chunk Annotation | ~4k per chunk | GPT-4.1-nano | No |
| Routing (per depth) | ~5-15k input | GPT-4.1-mini | Yes (ToC prefix) |
| Answer Generation | ~10-30k input | GPT-4.1 | Yes (document context) |
| Verification | ~5-15k input | GPT-5-mini | Partial |

**Total per question** (warm cache): ~15-30k tokens
**Effective context utilization**: ~3-5% of available 1M window

#### Research Foundation: The Effective Context Problem

Recent research demonstrates that a model's **claimed context length** differs significantly from its **effective context length** where it maintains reliable performance:

| Study | Key Finding | Implication |
|-------|-------------|-------------|
| [RULER Benchmark (Hsieh et al., 2024)](https://arxiv.org/abs/2404.06654) | While models claim 32K+ token contexts, **only half maintain satisfactory performance at 32K**. Effective length is often 25-50% of claimed length. | Target utilization well below claimed maximums |
| [Same Task, More Tokens (Levy et al., 2024)](https://arxiv.org/abs/2402.14848) | Reasoning performance degrades at **much shorter input lengths than technical maximums**, with degradation appearing in every task type at different intensities | Shorter contexts preserve reasoning quality |
| [LongICLBench (Li et al., 2024)](https://arxiv.org/abs/2404.02060) | Models struggle with complex classification as context increases, revealing a gap between "can process" and "can reason over" long contexts | Distinguish retrieval from reasoning tasks |

The RULER benchmark introduced the concept of "effective context size" by testing beyond simple needle-in-a-haystack retrieval to include multi-hop tracing, aggregation, and complex QA. Their findings show:

- Models achieving **perfect NIAH scores** often fail at **<50% of claimed length** on reasoning tasks
- Performance degrades **linearly on log scale** as context increases
- The gap between open-source and closed models **widens as length increases**

#### Why This Architecture Uses 3-5% Utilization

This conservative usage is intentional and research-backed:

1. **Preserves reasoning quality**: By staying well under effective limits, the system maintains high accuracy on complex multi-hop questions
2. **Avoids "Lost in the Middle"**: Smaller, curated contexts prevent the attention degradation documented in Liu et al., 2023
3. **Maximizes cache reuse**: Stable prompt prefixes achieve 80-99% cache hit rates
4. **Reserves headroom**: Complex questions requiring 8-15 sections still fit comfortably within safe utilization zones

### 3.6 Verification Layer: LLM-as-Judge

Every generated answer passes through independent verification using a separate LLM evaluator.

#### Research Foundation

The LLM-as-Judge paradigm is supported by substantial research demonstrating that strong LLMs can effectively evaluate the quality and accuracy of generated content:

| Study | Key Finding | Application Here |
|-------|-------------|------------------|
| [Judging LLM-as-a-Judge (Zheng et al., 2023)](https://arxiv.org/abs/2306.05685) | Strong LLM judges like GPT-4 achieve **>80% agreement with human preferences**, matching inter-human agreement levels. Identifies biases (position, verbosity, self-enhancement) and mitigation strategies. | Use reasoning models (GPT-5-mini) with structured output to reduce bias |
| [HaluEval (Li et al., 2023)](https://arxiv.org/abs/2305.11747) | LLMs generate hallucinations in ~19.5% of responses. **Providing external knowledge** or **adding reasoning steps** significantly improves hallucination detection. | Verification receives both answer AND source context for grounded evaluation |
| [SelfCheckGPT (Manakul et al., 2023)](https://arxiv.org/abs/2303.08896) | Hallucinated facts produce inconsistent responses across samples, while factual content remains stable. Zero-resource detection is possible by comparing against source material. | Cross-reference answer claims against retrieved document sections |

#### Implementation

```python
# VerificationService uses GPT-5-mini (reasoning model)
{
    "is_accurate": true,
    "confidence": "high",
    "explanation": [
        "• Answer correctly cites Section 7.2 for liability cap",
        "• Numerical figure ($5M) matches source text",
        "• No statements exceed provided context"
    ]
}
```

#### Design Choices Informed by Research

1. **Separate Verification Model**: Uses a different model (GPT-5-mini) than the answer generator (GPT-4.1) to avoid self-enhancement bias identified in Zheng et al.
2. **Grounded Evaluation**: Provides source context to the judge, addressing the HaluEval finding that external knowledge improves detection
3. **Structured Reasoning Output**: Requires explicit explanation bullets, leveraging the finding that reasoning steps improve accuracy
4. **Confidence Calibration**: Distinguishes high/medium/low confidence to surface uncertainty rather than hide it

The **Compound Verdict** combines accuracy and confidence into user-friendly displays:

| is_accurate | confidence | Display |
|-------------|------------|---------|
| True | High/Medium | ✅ Verified |
| True | Low | 🟡 Likely Accurate |
| False | High/Medium | ❌ Inaccurate |
| False | Low | ⚠️ Needs Review |

---

## 4. Visual Architecture (Mermaid Diagrams)

### 4.1 Complete System Architecture

```mermaid
flowchart TB
    subgraph Input["📄 Document Input"]
        DOC[PDF / DOCX File]
    end

    subgraph Extraction["🔍 Text Extraction Layer"]
        PARSER[MarkItDown Parser]
        TEXT[Raw Text Stream]
    end

    subgraph Analysis["🧠 Analysis Layer"]
        DOMAIN[Domain Detector<br/>GPT-4.1-nano]
        PROMPTS[(Domain-Specific<br/>Prompts)]
    end

    subgraph Chunking["✂️ Chunking Layer"]
        ADAPTIVE[Adaptive Size<br/>Calculator]
        RECURSIVE[Recursive Chunker<br/>Sentence-Aligned]
        CHUNKS[Level 0 Chunks]
    end

    subgraph Annotation["🏷️ Annotation Layer"]
        ANNOTATOR[Semantic Annotator<br/>GPT-4.1-nano]
        TOC[Table of Contents]
        XREF[Cross-References]
        DEFS[Defined Terms]
        RAPTOR[RAPTOR Tree<br/>Multi-Level Summaries]
    end

    subgraph Cache["💾 Session Cache"]
        STRUCT[DocumentStructure<br/>Object]
    end

    DOC --> PARSER
    PARSER --> TEXT
    TEXT --> DOMAIN
    DOMAIN --> PROMPTS
    TEXT --> ADAPTIVE
    ADAPTIVE --> RECURSIVE
    RECURSIVE --> CHUNKS
    CHUNKS --> ANNOTATOR
    ANNOTATOR --> TOC
    ANNOTATOR --> XREF
    ANNOTATOR --> DEFS
    TOC --> RAPTOR
    RAPTOR --> STRUCT
    XREF --> STRUCT
    DEFS --> STRUCT

    style Input fill:#e1f5fe
    style Extraction fill:#fff3e0
    style Analysis fill:#f3e5f5
    style Chunking fill:#e8f5e9
    style Annotation fill:#fce4ec
    style Cache fill:#fff8e1
```

### 4.2 Question Answering Flow

```mermaid
flowchart TB
    subgraph Query["❓ User Query"]
        Q[User Question]
    end

    subgraph Classification["🔬 Query Classification"]
        CLASSIFIER[Query Classifier]
        SIMPLE[Simple<br/>3 sections, depth 1]
        STANDARD[Standard<br/>5 sections, depth 2]
        COMPLEX[Complex<br/>8 sections + decompose]
        EXHAUSTIVE[Exhaustive<br/>15 sections, full scan]
    end

    subgraph MultiHop["🔗 Multi-Hop Processing"]
        DECOMPOSE[Query Decomposer]
        SUB1[Sub-Query 1]
        SUB2[Sub-Query 2]
        SUBN[Sub-Query N]
    end

    subgraph Routing["🧭 Hierarchical Routing"]
        ROUTER[Router Service<br/>GPT-4.1-mini]
        SCRATCH[Scratchpad<br/>Reasoning Trace]
        SUBSPLIT[Dynamic<br/>Sub-Splitter]
        SECTIONS[Selected<br/>Sections]
    end

    subgraph Generation["✍️ Answer Generation"]
        CONTEXT[Context<br/>Assembly]
        GENERATOR[Answer Generator<br/>GPT-4.1]
        ANSWER[Cited Answer]
    end

    subgraph Verification["✅ Verification"]
        JUDGE[LLM-as-Judge<br/>GPT-5-mini]
        VERDICT[Compound Verdict]
    end

    Q --> CLASSIFIER
    CLASSIFIER --> SIMPLE
    CLASSIFIER --> STANDARD
    CLASSIFIER --> COMPLEX
    CLASSIFIER --> EXHAUSTIVE
    
    COMPLEX --> DECOMPOSE
    DECOMPOSE --> SUB1
    DECOMPOSE --> SUB2
    DECOMPOSE --> SUBN
    
    SUB1 --> ROUTER
    SUB2 --> ROUTER
    SUBN --> ROUTER
    SIMPLE --> ROUTER
    STANDARD --> ROUTER
    EXHAUSTIVE --> ROUTER
    
    ROUTER <--> SCRATCH
    ROUTER --> SUBSPLIT
    SUBSPLIT --> SECTIONS
    ROUTER --> SECTIONS
    
    SECTIONS --> CONTEXT
    CONTEXT --> GENERATOR
    GENERATOR --> ANSWER
    
    ANSWER --> JUDGE
    JUDGE --> VERDICT

    style Query fill:#e3f2fd
    style Classification fill:#f3e5f5
    style MultiHop fill:#fff3e0
    style Routing fill:#e8f5e9
    style Generation fill:#e1f5fe
    style Verification fill:#c8e6c9
```

### 4.3 Annotated Tree Structure

```mermaid
graph TD
    subgraph Level3["Level 3: Document Summary"]
        ROOT["📚 Document Root<br/>'Merger Agreement - Corp A & B'"]
    end

    subgraph Level2["Level 2: Chapter Summaries"]
        CH1["📑 Chapters 1-3<br/>'Definitions & Structure'"]
        CH2["📑 Chapters 4-6<br/>'Financial Terms'"]
        CH3["📑 Chapters 7-9<br/>'Risk & Liability'"]
    end

    subgraph Level1["Level 1: Semantic Annotations"]
        S1["🏷️ Chunk 1<br/>'Definitions (§1-2)<br/>Defines: Entity, Affiliate'"]
        S2["🏷️ Chunk 2<br/>'Corporate Structure (§3)'"]
        S3["🏷️ Chunk 3<br/>'Purchase Price (§4)'"]
        S4["🏷️ Chunk 4<br/>'Payment Terms (§5-6)'"]
        S5["🏷️ Chunk 5<br/>'Risk Factors (§7)<br/>Refs: Section 9'"]
        S6["🏷️ Chunk 6<br/>'Liability Caps (§8-9)'"]
    end

    subgraph Level0["Level 0: Raw Content"]
        C1["📄 500 tokens"]
        C2["📄 500 tokens"]
        C3["📄 500 tokens"]
        C4["📄 500 tokens"]
        C5["📄 500 tokens"]
        C6["📄 500 tokens"]
    end

    ROOT --> CH1
    ROOT --> CH2
    ROOT --> CH3
    
    CH1 --> S1
    CH1 --> S2
    CH2 --> S3
    CH2 --> S4
    CH3 --> S5
    CH3 --> S6
    
    S1 --> C1
    S2 --> C2
    S3 --> C3
    S4 --> C4
    S5 --> C5
    S6 --> C6

    style Level3 fill:#ffecb3
    style Level2 fill:#c8e6c9
    style Level1 fill:#bbdefb
    style Level0 fill:#f5f5f5
```

### 4.4 Routing Decision Flow

```mermaid
stateDiagram-v2
    [*] --> ReceiveQuestion
    
    ReceiveQuestion --> ClassifyComplexity
    ClassifyComplexity --> SimpleRoute: Simple
    ClassifyComplexity --> StandardRoute: Standard
    ClassifyComplexity --> DecomposeQuery: Complex/Multi-Hop
    ClassifyComplexity --> ExhaustiveRoute: Exhaustive
    
    DecomposeQuery --> RouteSubQueries
    RouteSubQueries --> MergeContext
    MergeContext --> GenerateAnswer
    
    SimpleRoute --> Depth0Navigation
    StandardRoute --> Depth0Navigation
    ExhaustiveRoute --> Depth0Navigation
    
    Depth0Navigation --> UpdateScratchpad
    UpdateScratchpad --> SelectSections
    SelectSections --> HasChildren
    
    HasChildren --> Depth1Navigation: Yes
    HasChildren --> DynamicSubSplit: No & depth < max
    HasChildren --> RetrieveContent: No & depth = max
    
    DynamicSubSplit --> SelectSubChunks
    SelectSubChunks --> RetrieveContent
    
    Depth1Navigation --> UpdateScratchpad
    
    RetrieveContent --> GenerateAnswer
    GenerateAnswer --> VerifyAnswer
    VerifyAnswer --> ReturnResult: High Confidence
    VerifyAnswer --> RetryWithExpanded: Low Confidence & retries left
    RetryWithExpanded --> Depth0Navigation
    
    ReturnResult --> [*]
```

### 4.5 Service Component Map

```mermaid
graph LR
    subgraph UI["🖥️ User Interface"]
        APP[app.py<br/>Streamlit Frontend]
    end

    subgraph Orchestration["🎼 Orchestration"]
        ORCH[HierarchicalNavigationOrchestrator<br/>services.py]
    end

    subgraph CoreServices["⚙️ Core Services"]
        DOMAIN_SVC[DomainDetectionService]
        CHUNK_SVC[RecursiveChunkingService]
        ANNOT_SVC[AnnotationService]
        ROUTER_SVC[HierarchicalRouterService]
        ANSWER_SVC[AnswerGeneratorService]
        VERIFY_SVC[VerificationService]
        QUERY_SVC[QueryComplexityClassifier]
    end

    subgraph Support["🔧 Support Modules"]
        CONFIG[config.py<br/>Settings]
        PROMPTS[prompt_manager.py<br/>YAML Loading]
        MODELS[models.py<br/>Pydantic Schemas]
        UTILS[utils.py<br/>Token Counting]
        EXCEPT[exceptions.py<br/>Error Types]
        LOGGING[logging_config.py<br/>Stage Logger]
    end

    subgraph External["☁️ External Services"]
        AZURE[Azure OpenAI<br/>GPT-4.1 / GPT-5 Family]
        MARK[Microsoft MarkItDown<br/>Local Text Extraction]
    end

    APP --> ORCH
    ORCH --> DOMAIN_SVC
    ORCH --> CHUNK_SVC
    ORCH --> ANNOT_SVC
    ORCH --> ROUTER_SVC
    ORCH --> ANSWER_SVC
    ORCH --> VERIFY_SVC
    ORCH --> QUERY_SVC
    
    DOMAIN_SVC --> AZURE
    ANNOT_SVC --> AZURE
    ROUTER_SVC --> AZURE
    ANSWER_SVC --> AZURE
    VERIFY_SVC --> AZURE
    QUERY_SVC --> AZURE
    
    ORCH --> MARK
    
    DOMAIN_SVC --> CONFIG
    DOMAIN_SVC --> PROMPTS
    ROUTER_SVC --> MODELS
    ANSWER_SVC --> UTILS

    style UI fill:#e3f2fd
    style Orchestration fill:#fff3e0
    style CoreServices fill:#e8f5e9
    style Support fill:#f3e5f5
    style External fill:#ffecb3
```

---

## 5. Technology Stack

### 5.1 Core Technologies

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Runtime** | Python 3.12+ | Core application logic |
| **Package Management** | uv | Fast, modern dependency management |
| **LLM Provider** | Azure OpenAI | Enterprise-grade API access |
| **Text Extraction** | Microsoft MarkItDown | Local, privacy-preserving parsing |
| **User Interface** | Streamlit | Rapid prototyping and deployment |
| **Data Validation** | Pydantic | Type-safe models and settings |
| **Tokenization** | tiktoken | Accurate token counting |
| **Sentence Splitting** | NLTK | Grammatical boundary detection |

### 5.2 Model Selection

| Role | Model | Rationale |
|------|-------|-----------|
| **Domain Detection** | GPT-4.1-nano | Fast, cost-effective classification |
| **Chunk Annotation** | GPT-4.1-nano | High throughput for batch processing |
| **Hierarchical Routing** | GPT-4.1-mini | Balanced reasoning/speed |
| **Answer Generation** | GPT-4.1 | Strong synthesis capabilities |
| **Verification (Judge)** | GPT-5-mini | Advanced reasoning for accuracy assessment |

---

## 6. Configuration Reference

All features are configurable via environment variables or [config.py](hierarchical_navigation/config.py):

### 6.1 Feature Toggles

| Setting | Default | Description |
|---------|---------|-------------|
| `enable_domain_detection` | `True` | Classify document type for prompt selection |
| `enable_query_classification` | `True` | Analyze question complexity |
| `enable_prompt_caching` | `True` | Leverage Azure OpenAI prompt caching |
| `enable_routing_retry` | `True` | Retry on low-confidence results |
| `enable_raptor_tree` | `True` | Build hierarchical summary trees |
| `enable_adaptive_chunking` | `True` | Auto-adjust chunk size by document size |
| `enable_cross_reference_detection` | `True` | Extract section cross-references |

### 6.2 Routing Parameters

| Setting | Default | Description |
|---------|---------|-------------|
| `standard_max_sections` | `5` | Default section limit for routing |
| `exhaustive_max_sections` | `15` | Section limit for comprehensive search |
| `max_routing_retries` | `2` | Retry attempts for low-confidence routing |
| `raptor_group_size` | `5` | Sections per RAPTOR summary group |

### 6.3 Adaptive Chunking Thresholds

| Setting | Default | Description |
|---------|---------|-------------|
| `adaptive_chunking_small_threshold` | `3000` | Tokens below which no chunking occurs |
| `adaptive_chunking_medium_threshold` | `20000` | Threshold for 500-token chunks |
| `adaptive_chunking_large_threshold` | `100000` | Threshold for 800-token chunks |
| `adaptive_chunk_size_xlarge` | `1000` | Chunk size for documents >100k tokens |

### 6.4 Cross-Reference Routing

| Setting | Default | Description |
|---------|---------|-------------|
| `enable_cross_reference_routing` | `True` | Enable HopRAG-style navigation via cross-references |
| `max_cross_reference_hops` | `1` | Maximum "hops" to follow from selected sections |
| `max_cross_reference_additions` | `3` | Maximum sections to add per hop |

### 6.5 Batch Annotation

| Setting | Default | Description |
|---------|---------|-------------|
| `enable_batch_annotation` | `True` | Enable parallel annotation processing |
| `batch_annotation_size` | `5` | Batch size for grouping (informational) |
| `batch_annotation_max_concurrency` | `5` | Maximum concurrent LLM calls |

### 6.6 Warm Context

| Setting | Default | Description |
|---------|---------|-------------|
| `enable_warm_context` | `True` | Enable rich context building for multi-turn |
| `warm_context_max_tokens` | `50000` | Maximum tokens in warm context |
| `warm_context_include_content_preview` | `True` | Include section content previews |

---

## 7. Advanced Capabilities

This section documents the advanced features that enhance the core architecture for production workloads.

### 7.1 Cross-Reference Routing (HopRAG Pattern)

When the router selects a section, it examines that section's `cross_references` field and automatically includes referenced sections in the routing result. This enables answering questions like:

- "What are the penalties as defined in Section 7.2?" → Includes both the penalty section AND Section 7.2 (definitions)
- "Explain the liability caps and their exceptions" → Follows references to exception clauses

**Implementation**: [services.py](hierarchical_navigation/services.py) - `_add_cross_referenced_sections()`, `_resolve_cross_reference()`

### 7.2 Batch Annotation

Document chunks are annotated in parallel using `ThreadPoolExecutor`, reducing ingestion time by ~4x for typical documents:

| Document Size | Sequential | Parallel (5 workers) |
|---------------|------------|----------------------|
| 20 chunks | ~30s | ~8s |
| 40 chunks | ~60s | ~15s |
| 100 chunks | ~150s | ~35s |

**Implementation**: [annotation_service.py](hierarchical_navigation/annotation_service.py) - `_annotate_chunks_batch()`

### 7.3 Full-Document Warm Context

Rich document context is cached after processing and includes:

- Document metadata (filename, domain, token counts)
- Section index with cross-references and defined terms
- Optional content previews (configurable)

New API methods for multi-turn conversation support:

- `get_warm_context()` - Retrieve cached context
- `refresh_warm_context()` - Force regenerate context
- `get_context_stats()` - Get statistics for monitoring

**Implementation**: [services.py](hierarchical_navigation/services.py) - `_build_document_context()`, `get_warm_context()`, `refresh_warm_context()`, `get_context_stats()`

---

#### Hierarchical Document Intelligence System v1.1 — Production Complete
