# 🧬 MedRAG — Complete Project Documentation

> **MedRAG: An Agent-Based Hybrid RAG System for Exploring Healthcare Research Papers**
>
> Built with Streamlit · FAISS + BM25 · LLaMA 3 via Groq · Python 3.11

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture & File Structure](#2-architecture--file-structure)
3. [Complete Pipeline Workflow](#3-complete-pipeline-workflow)
4. [All 12 Agents — Detailed](#4-all-12-agents--detailed)
5. [Core Modules](#5-core-modules)
6. [Authentication & User Management](#6-authentication--user-management)
7. [Database Schema](#7-database-schema)
8. [Groq API Key Rotation System](#8-groq-api-key-rotation-system)
9. [UI Views & Pages](#9-ui-views--pages)
10. [Developer Portal](#10-developer-portal)
11. [Styling & Dark Mode Theme](#11-styling--dark-mode-theme)
12. [Evaluation System](#12-evaluation-system)
13. [Configuration Reference](#13-configuration-reference)
14. [Technology Stack](#14-technology-stack)

---

## 1. Project Overview

MedRAG is a **multi-agent Retrieval-Augmented Generation (RAG)** system designed for healthcare research paper analysis. It allows researchers to:

- **Upload** multiple PDF research papers
- **Ask questions** and get evidence-grounded answers with inline citations
- **Summarize** individual papers with structured breakdowns
- **Compare** multiple papers across dimensions (methodology, results, datasets)
- **Visualize** knowledge graphs showing entity relationships
- **Detect research gaps** via clustering analysis
- **Track citations** with a formal bibliography system

The system uses **12 specialized AI agents** coordinated by a central orchestrator, combining **semantic search (FAISS)**, **keyword search (BM25)**, and **LLM generation (Groq API)** in a hybrid retrieval pipeline.

---

## 2. Architecture & File Structure

```
Major_project/
├── app.py                          # Main Streamlit entry point
├── database.py                     # SQLite DB (users, developers, activity logs)
├── evaluate.py                     # Automated evaluation pipeline
├── requirements.txt                # Python dependencies
├── .env                            # API keys & environment variables
├── .streamlit/config.toml          # Streamlit theme & server config
│
├── core/                           # Core infrastructure
│   ├── config.py                   # Pydantic settings from .env
│   ├── models.py                   # All data models (20+ dataclasses)
│   ├── orchestrator.py             # Central pipeline controller
│   └── groq_pool.py                # Multi-key API rotation pool
│
├── agents/
│   ├── ingestion/                  # Document processing pipeline
│   │   ├── parsing_agent.py        # PDF → text extraction (PyMuPDF)
│   │   ├── chunking_agent.py       # Text → 512-token chunks
│   │   └── indexing_agent.py       # Chunks → FAISS + BM25 indexes
│   │
│   ├── retrieval/                  # Query & search pipeline
│   │   ├── query_classifier.py     # Intent classification (4 types)
│   │   └── retrieval_agent.py      # Hybrid search with RRF fusion
│   │
│   ├── analysis/                   # Analysis & generation
│   │   ├── extraction_agent.py     # Entity extraction (regex + LLM)
│   │   ├── gap_detection.py        # K-Means clustering for research gaps
│   │   └── llm_generator.py        # Response generation (4 templates)
│   │
│   └── synthesis/                  # Post-processing & visualization
│       ├── citation_agent.py       # Citation registry + claim attribution
│       ├── validation_agent.py     # Faithfulness validation
│       ├── knowledge_graph.py      # Triple extraction → NetworkX graph
│       └── visualization.py        # Plotly chart generation
│
├── ui/                             # Streamlit UI views
│   ├── styles.py                   # Global CSS dark theme (500 lines)
│   ├── sidebar.py                  # Sidebar: upload, agents, stats
│   ├── auth_view.py                # Login/signup authentication
│   ├── chat_view.py                # Research Chat (Q&A)
│   ├── summary_view.py             # Paper summarization
│   ├── compare_view.py             # Multi-paper comparison
│   ├── citation_view.py            # Citation registry & bibliography
│   ├── graph_view.py               # Interactive knowledge graph
│   ├── analytics_view.py           # Analytics dashboard & gap analysis
│   ├── about_developers_view.py    # Team member profiles
│   └── developer_view.py           # Admin portal (dev-only)
│
└── data/                           # Runtime data (auto-created)
    ├── medrag.db                   # SQLite database
    ├── uploads/                    # Uploaded PDFs
    ├── parsed/                     # Extracted text
    ├── chunks/                     # Chunk data
    ├── indexes/                    # FAISS + BM25 indexes
    ├── graphs/                     # Knowledge graph (GraphML)
    └── dev_photos/                 # Developer profile pictures
```

> [!NOTE]
> Total codebase: **37 Python files**, ~200KB of source code (excluding venv and data).

---

## 3. Complete Pipeline Workflow

```mermaid
flowchart TD
    subgraph UPLOAD["📄 Document Upload"]
        A["User uploads PDFs"] --> B["Save to data/uploads/"]
    end

    subgraph INGESTION["🔧 Ingestion Pipeline"]
        B --> C["1. Parser Agent<br/>PDF → text + metadata"]
        C --> D["2. Citation Registry<br/>Assign [1], [2], [3] refs"]
        D --> E["3. Chunker Agent<br/>Text → 512-token chunks"]
        E --> F["4. Indexer Agent<br/>Build FAISS + BM25"]
    end

    subgraph QUERY["🔍 Query Pipeline"]
        G["User asks question"] --> H["5. Query Classifier<br/>Detect intent + entities"]
        H --> I["6. Retrieval Agent<br/>Hybrid search (RRF fusion)"]
        I --> J{"Intent?"}
        J -->|COMPARE| K["Diversify results<br/>Round-robin multi-doc"]
        J -->|ANSWER/SUMMARIZE/GAP| L["Standard top-K"]
        K --> M["7. Extraction Agent<br/>Extract entities from chunks"]
        L --> M
        M --> N["8. LLM Generator<br/>Generate response"]
        N --> O["9. Validation Agent<br/>Check faithfulness"]
        O --> P["10. Citation Agent<br/>Attribute claims to sources"]
        P --> Q["Display answer to user"]
    end

    subgraph ANALYSIS["📊 Analysis Pipeline"]
        R["User clicks Analyze"] --> S["11. Gap Detection Agent<br/>K-Means clustering"]
        R --> T["12. Knowledge Graph Agent<br/>Extract triples → graph"]
        S --> U["Gap Report + UMAP plot"]
        T --> V["Interactive graph visualization"]
    end

    F --> G
    F --> R
```

### Pipeline Details

| Pipeline | Trigger | Steps | LLM Calls |
|----------|---------|-------|-----------|
| **Ingestion** | "Process Documents" button | Parse → Register → Chunk → Index | 0 |
| **Query (Answer)** | Chat input | Classify → Retrieve → Extract → Generate → Validate → Attribute | ~15-20 |
| **Query (Compare)** | Compare tab | Same + diversification step | ~15-20 |
| **Query (Summarize)** | Summary tab | Same pipeline with summarize intent | ~15-20 |
| **Analysis** | Analytics tab | Gap detection + KG extraction | 1 per chunk (up to 20) |

---

## 4. All 12 Agents — Detailed

### Agent 1: Parser Agent
| Property | Detail |
|----------|--------|
| **File** | [parsing_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/ingestion/parsing_agent.py) |
| **Purpose** | Extract clean text and metadata from PDF files |
| **Input** | PDF file path |
| **Output** | `Document` (full_text, per-page text, DocumentMetadata) |
| **Library** | PyMuPDF (fitz) |
| **LLM Calls** | None — purely rule-based |
| **Key Methods** | `parse()`, `_clean_page()`, `_extract_metadata()` |

**How it works:** Opens PDF with PyMuPDF, extracts text page-by-page, removes headers/footers/page numbers via regex. Extracts metadata including title (from PDF metadata or first line of first page), authors (from zone between title and abstract using heuristics), DOI, year, journal, volume, issue, pages, and URL via regex patterns.

---

### Agent 2: Chunker Agent
| Property | Detail |
|----------|--------|
| **File** | [chunking_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/ingestion/chunking_agent.py) |
| **Purpose** | Split documents into overlapping token chunks |
| **Input** | `Document` |
| **Output** | `list[Chunk]` |
| **Library** | NLTK (sentence tokenizer) |
| **LLM Calls** | None |
| **Key Methods** | `chunk()`, `_slide_back()`, `_force_split()` |

**How it works:** Sentence-tokenizes the full text, then accumulates sentences until hitting the 512-token budget. Emits a chunk and slides back 64 tokens of overlap for context continuity. Handles extremely long sentences via word-level force splitting. Tracks character offsets to map chunks back to page numbers.

---

### Agent 3: Indexer Agent
| Property | Detail |
|----------|--------|
| **File** | [indexing_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/ingestion/indexing_agent.py) |
| **Purpose** | Build dual semantic + keyword search indexes |
| **Input** | `list[Chunk]` |
| **Output** | FAISS index + BM25 index (persisted to disk) |
| **Libraries** | sentence-transformers, faiss-cpu, rank-bm25 |
| **LLM Calls** | None (uses local embedding model) |
| **Storage** | `data/indexes/faiss.index`, `bm25.pkl`, `chunk_meta.json` |

**How it works:** Encodes all chunks using `all-MiniLM-L6-v2` SentenceTransformer (384-dim embeddings), builds FAISS `IndexFlatIP` (inner product for cosine similarity on normalized vectors), and builds BM25Okapi index with stop-word removal. All persisted to disk for reload.

---

### Agent 4: Query Classifier
| Property | Detail |
|----------|--------|
| **File** | [query_classifier.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/retrieval/query_classifier.py) |
| **Purpose** | Classify user queries into intent categories |
| **Input** | Raw query string |
| **Output** | `ClassifiedQuery` (intent, entities, refined_query) |
| **LLM Calls** | 1 call (temperature=0.1, max_tokens=300) |

**Four Intent Types:**
| Intent | Triggers |
|--------|----------|
| `ANSWER` | Direct questions, "what is", "how does" |
| `COMPARE` | "compare", "versus", "difference between" |
| `GAP_ANALYSIS` | "gap", "missing", "limitation", "future" |
| `SUMMARIZE` | "summarize", "overview", "key findings" |

**Fallback:** If LLM classification fails, uses regex-based keyword matching as a rule-based fallback.

---

### Agent 5: Retrieval Agent
| Property | Detail |
|----------|--------|
| **File** | [retrieval_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/retrieval/retrieval_agent.py) |
| **Purpose** | Hybrid search combining semantic + keyword results |
| **Input** | `ClassifiedQuery` |
| **Output** | `list[SearchResult]` (ranked by RRF score) |
| **LLM Calls** | None |

**Reciprocal Rank Fusion (RRF) Formula:**

$$\text{Score}(d) = \frac{w_s}{k + \text{rank}_s(d)} + \frac{w_k}{k + \text{rank}_k(d)}$$

where $k = 60$ (smoothing constant)

**Intent-Aware Weighting:**
| Intent | Semantic Weight | Keyword Weight |
|--------|----------------|----------------|
| ANSWER | 0.50 | 0.50 |
| COMPARE | 0.60 | 0.40 |
| GAP_ANALYSIS | 0.70 | 0.30 |
| SUMMARIZE | 0.55 | 0.45 |

---

### Agent 6: Extraction Agent
| Property | Detail |
|----------|--------|
| **File** | [extraction_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/analysis/extraction_agent.py) |
| **Purpose** | Extract structured entities from text chunks |
| **Input** | `Chunk` or `list[Chunk]` |
| **Output** | `list[ExtractedEntity]` |
| **LLM Calls** | 1 call per chunk (temperature=0.1, max_tokens=1000) |

**Two-tier extraction:**
1. **Tier 1 — Regex:** Patterns for metrics (accuracy, F1, AUC, precision, recall), hardware (NVIDIA GPUs, TPUs), training time, datasets (MIMIC, ImageNet, CIFAR, etc.)
2. **Tier 2 — LLM:** Catches entities regex missed, returns JSON with entity_type, name, value, context

**Entity types:** `dataset`, `metric`, `hardware`, `method`

---

### Agent 7: LLM Generator
| Property | Detail |
|----------|--------|
| **File** | [llm_generator.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/analysis/llm_generator.py) |
| **Purpose** | Generate context-grounded responses with intent-specific templates |
| **Input** | `ClassifiedQuery`, `list[SearchResult]` |
| **Output** | `GeneratedResponse` (answer, reasoning_steps, confidence) |
| **LLM Calls** | 1 main call (temperature from settings) |

**Four Response Templates:**

| Template | Output Structure | Max Chars | Max Chunks | Max Tokens |
|----------|-----------------|-----------|------------|------------|
| `ANSWER` | Direct answer + evidence + caveats | 10,000 | 7 | 4,096 |
| `COMPARE` | 2-3 markdown comparison tables + narrative | 16,000 | 12 | 6,144 |
| `GAP_ANALYSIS` | Covered areas + gaps + contradictions + future | 12,000 | 8 | 4,096 |
| `SUMMARIZE` | Executive Summary + Contributions + Methods + Results + Limitations | 14,000 | 10 | 5,120 |

**Context building:** Assembles source-annotated context with document metadata headers from the citation registry, enabling author attribution in generated responses.

---

### Agent 8: Validation Agent
| Property | Detail |
|----------|--------|
| **File** | [validation_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/synthesis/validation_agent.py) |
| **Purpose** | Validate answers for faithfulness against source material |
| **Input** | Answer text, search results, base confidence |
| **Output** | `ValidationReport` (faithfulness_score, claims analysis, reflection) |
| **LLM Calls** | N+2 calls (1 decompose + N verify + 1 reflect) |

**Three-step validation:**
1. **Decompose:** Split answer into atomic claims (JSON array)
2. **Verify:** Check each claim against source context (true/false per claim)
3. **Self-Reflect:** Review for logical errors, contradictions (confidence adjustment -0.3 to 0.0)

**Final Confidence Formula:**

$$\text{Confidence} = 0.6 \times \text{faithfulness} + 0.4 \times (\text{base\_confidence} + \text{adjustment})$$

---

### Agent 9: Citation Agent (3 sub-components)
| Property | Detail |
|----------|--------|
| **File** | [citation_agent.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/synthesis/citation_agent.py) |
| **Size** | Largest agent file (28KB, ~700 lines) |

#### 9a. CitationRegistry
- Assigns stable, monotonically increasing reference numbers [1], [2], [3]... to documents
- Session-level (stored in `st.session_state`)
- Methods: `register()`, `get_all()`, `format_citation_label()`, `format_citation_text()` (IEEE-style)

#### 9b. ClaimAttributor
- Decomposes LLM answers into atomic claims
- Verifies each claim against source chunks (supported/partially/not_supported/insufficient)
- Injects inline `[N]` citation markers into the answer
- **LLM Calls:** 3 types — decompose (1), verify (1 per claim), inject citations (1)

#### 9c. CitationFormatter
- Renders attribution results as styled HTML
- Color-coded claim status: green (supported), yellow (partial), red (unsupported), gray (insufficient)
- Renders formatted reference list with DOI/URL links

---

### Agent 10: Knowledge Graph Agent
| Property | Detail |
|----------|--------|
| **File** | [knowledge_graph.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/synthesis/knowledge_graph.py) |
| **Purpose** | Extract (Subject, Predicate, Object) triples, build graph |
| **Input** | `list[Chunk]` (first 20 chunks) |
| **Output** | `list[Triple]`, `nx.DiGraph` (saved as GraphML) |
| **LLM Calls** | 1 per chunk (with 0.5s delay for rate limiting) |
| **Library** | NetworkX, streamlit-agraph |

**Node Type Color Scheme:**
| Type | Color |
|------|-------|
| Paper | `#3B82F6` (blue) |
| Method | `#06B6D4` (cyan) |
| Dataset | `#10B981` (emerald) |
| Metric | `#F59E0B` (amber) |
| Result | `#EC4899` (pink) |

---

### Agent 11: Gap Detection Agent
| Property | Detail |
|----------|--------|
| **File** | [gap_detection.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/analysis/gap_detection.py) |
| **Purpose** | Identify research gaps via K-Means clustering |
| **Input** | Chunk embeddings (N×384), chunk IDs, texts |
| **Output** | `GapReport` (clusters, gaps, optimal_k, silhouette_score) |
| **Library** | scikit-learn (KMeans, silhouette_score) |
| **LLM Calls** | None |

**Three gap types detected:**
1. **Sparse clusters** — density < 0.7× average → under-explored topics
2. **Niche clusters** — size < 0.4× average but coherent → specialized niches
3. **Inter-cluster voids** — centroid distance > 1.3× median → unexplored territory between topics

---

### Agent 12: Visualization Agent
| Property | Detail |
|----------|--------|
| **File** | [visualization.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/agents/synthesis/visualization.py) |
| **Purpose** | Generate Plotly charts for analytics |
| **Input** | Entities, embeddings, GapReport |
| **Output** | Plotly `go.Figure` objects |
| **Library** | Plotly, pandas, UMAP (optional, PCA fallback) |
| **LLM Calls** | None |

**Charts generated:**
- Metrics comparison table
- Dataset usage distribution (bar)
- Method frequency (horizontal bar, top 15)
- UMAP/PCA cluster scatter plot (2D, color-coded)
- Gap summary chart (dual-axis: cluster sizes + density)

---

## 5. Core Modules

### 5.1 Orchestrator ([orchestrator.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/core/orchestrator.py))

The central controller that chains all agents. Three main methods:

| Method | Pipeline | Description |
|--------|----------|-------------|
| `ingest(file_paths)` | Ingestion | Parse → Register → Chunk → Index |
| `query(query_text, ...)` | Query | Classify → Retrieve → Extract → Generate → Validate → Attribute |
| `analyze()` | Analysis | Gap Detection + Knowledge Graph |

**Key behavior for COMPARE queries:** The `_diversify_results()` method ensures round-robin multi-document coverage — at least `max(2, final_k/num_docs)` chunks per document, then fills remaining slots by score. This prevents one dominant paper from overshadowing others in comparisons.

### 5.2 Data Models ([models.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/core/models.py))

All 20+ Pydantic `BaseModel` classes shared across the system:

| Category | Models |
|----------|--------|
| **Ingestion** | `DocumentMetadata`, `Document`, `Chunk` |
| **Retrieval** | `QueryIntent` (Enum), `ClassifiedQuery`, `SearchResult` |
| **Analysis** | `ExtractedEntity`, `ReasoningStep`, `GeneratedResponse`, `ClusterInfo`, `GapReport` |
| **Synthesis** | `Triple`, `ValidationReport` |
| **Citations** | `BibliographicMetadata`, `CitationEntry`, `EvidenceStatus` (Enum), `ClaimAttribution`, `AttributionReport` |
| **UI** | `AgentState` (Enum: IDLE/RUNNING/DONE/ERROR), `AgentStatus` |

---

## 6. Authentication & User Management

### Login/Signup Flow

```mermaid
flowchart TD
    A["App loads"] --> B{"User in session_state?"}
    B -->|Yes| C["Render main app"]
    B -->|No| D["Show Auth View"]
    D --> E{"Login or Signup?"}
    E -->|Login| F["Email + Password"]
    F --> G["bcrypt.checkpw() verify"]
    G -->|Pass| H["Store user in session_state"]
    G -->|Fail| I["Show error"]
    E -->|Signup| J["Name + Email + Password + Role"]
    J --> K["bcrypt.hashpw() + gensalt()"]
    K --> L["INSERT into users table"]
    L -->|Success| H
    L -->|Duplicate email| M["Show error"]
    H --> C
```

### Authentication Details

| Feature | Implementation |
|---------|---------------|
| **Password Hashing** | bcrypt with auto-generated salt (`bcrypt.hashpw` + `bcrypt.gensalt()`) |
| **Session Management** | `st.session_state["authenticated_user"]` stores user dict (id, name, email, role, created_at) |
| **Signup Validation** | Non-empty fields, valid email (regex), min 6-character password |
| **User Roles** | "Student" (default) or "Researcher" (chosen at signup) |
| **Developer Accounts** | Pre-seeded in DB with password `admin@123`, checked via `is_developer(email)` |
| **Logout** | Clears all `st.session_state` and reruns |
| **Remember Me / Forgot Password** | UI placeholders only — not functional |

### User Roles & Access

| Feature | Student | Researcher | Developer |
|---------|---------|------------|-----------|
| Upload & Process Papers | ✅ | ✅ | ✅ |
| Chat (Q&A) | ✅ | ✅ | ✅ |
| Summary, Compare, Citations | ✅ | ✅ | ✅ |
| Knowledge Graph | ✅ | ✅ | ✅ |
| Analytics & Gap Detection | ✅ | ✅ | ✅ |
| About Developers | ✅ | ✅ | ✅ |
| **Developer Portal** | ❌ | ❌ | ✅ |

---

## 7. Database Schema

**Database:** SQLite at `data/medrag.db`

### Table: `users`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INTEGER | PK AUTOINCREMENT | User ID |
| name | TEXT | NOT NULL | Full name |
| email | TEXT | NOT NULL UNIQUE | Email address |
| password_hash | TEXT | NOT NULL | bcrypt hash (UTF-8 string) |
| role | TEXT | NOT NULL DEFAULT 'Student' | "Student" or "Researcher" |
| created_at | TEXT | NOT NULL | ISO 8601 timestamp |

### Table: `developers`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INTEGER | PK AUTOINCREMENT | Developer ID |
| dev_name | TEXT | NOT NULL | Developer name |
| email | TEXT | NOT NULL UNIQUE | Email address |
| password_hash | TEXT | NOT NULL | bcrypt hash |
| dev_role | TEXT | NOT NULL DEFAULT 'Developer' | e.g., "Lead AI & RAG Architect" |
| access_level | TEXT | NOT NULL DEFAULT 'admin' | Always 'admin' for seeded devs |

### Table: `activity_logs`
| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| id | INTEGER | PK AUTOINCREMENT | Log ID |
| user_id | INTEGER | NOT NULL, FK→users(id) | Who triggered it |
| agent_name | TEXT | NOT NULL | Which agent was invoked |
| query_text | TEXT | NOT NULL DEFAULT '' | User's query |
| description | TEXT | NOT NULL DEFAULT '' | Activity description |
| papers_referenced | TEXT | NOT NULL DEFAULT '' | Paper filenames |
| timestamp | TEXT | NOT NULL | ISO 8601 timestamp |

### Pre-seeded Developer Accounts (4)

| Name | Role | Email |
|------|------|-------|
| **Chandana B** | Lead AI & RAG Architect | chandanaachar2006@gmail.com |
| **Bindu D** | Backend & Database Engineer | bindudevaraj117@gmail.com |
| **Anushree Raj S R** | Full-Stack & UI/UX Specialist | anushreemeera866@gmail.com |
| **Sharanya K** | Evaluation & Citation Specialist | sharanyaacharya1410@gmail.com |

> [!IMPORTANT]
> All developer accounts are seeded with password **`admin@123`** and are also inserted into the `users` table with "Researcher" role for normal login.

---

## 8. Groq API Key Rotation System

### How It Works

```mermaid
flowchart LR
    subgraph Pool["GroqKeyPool"]
        K1["Key 1"] --> K2["Key 2"] --> K3["Key 3"] --> K4["Key 4"]
        K4 -.->|cycle| K1
    end

    Q["API Call"] --> C{"Current Key"}
    C --> S{"Success?"}
    S -->|Yes| R["Return Response"]
    S -->|429 Rate Limit| ROT["Rotate to Next Key"]
    ROT --> C
    S -->|500/502/503| BACK["Exponential Backoff"]
    BACK -->|Retry| C
    S -->|All keys exhausted| ERR["Raise Error"]
```

### Configuration ([.env](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/.env))

```env
GROQ_API_KEY=gsk_...      # Primary key
GROQ_API_KEY_2=gsk_...    # Fallback key 2
GROQ_API_KEY_3=gsk_...    # Fallback key 3
GROQ_API_KEY_4=gsk_...    # Fallback key 4
```

### Retry Strategy

| Scenario | Behavior |
|----------|----------|
| **429 Rate Limit** | Immediately rotate to next API key |
| **500/502/503/504 Server Error** | Exponential backoff (1s, 2s, 4s... up to 30s max) + jitter, then retry |
| **Timeout / Network Error** | Same backoff + retry |
| **401 Auth Error** | Raise immediately (non-retryable) |
| **413 Request Too Large** | Raise immediately (non-retryable) |
| **Token Limit Exceeded** | Raise immediately (non-retryable) |
| **All keys × 3 retries exhausted** | Raise last error |

**Max total attempts:** `num_keys × 3` = up to **12 attempts** with 4 keys

### Metrics Collection

Every API call records `LLMCallMetrics`:
- Model name, latency (ms), input/output/total tokens
- Number of retries, error list, success/failure
- Aggregated into summary stats (avg/min/max latency, total tokens)
- History capped at 100 recent calls

### Free Tier Limits

| Resource | Groq Free Tier |
|----------|---------------|
| Tokens Per Day (TPD) | 200,000 per key |
| Requests Per Minute | ~30 |
| Model | `openai/gpt-oss-120b` |

> [!TIP]
> With 4 keys, you get **800,000 TPD total**. Create keys at [console.groq.com/keys](https://console.groq.com/keys). After changing keys in `.env`, **restart the Streamlit server** (settings are cached with `@lru_cache`).

---

## 9. UI Views & Pages

### Navigation Bar

Custom button-based navigation (not Streamlit tabs) with 8 pages:

| # | Tab Label | View Function | Description |
|---|-----------|---------------|-------------|
| 0 | **Chat** | `render_chat_view()` | Conversational Q&A with papers |
| 1 | **Summary** | `render_summary_view()` | Structured paper summaries |
| 2 | **Compare** | `render_compare_view()` | Multi-paper comparison tables |
| 3 | **Citations** | `render_citation_view()` | Citation registry & bibliography |
| 4 | **Knowledge Graph** | `render_graph_view()` | Interactive entity graph |
| 5 | **Analytics** | `render_analytics_view()` | Charts, metrics, gap analysis |
| 6 | **About Developers** | `render_about_developers_view()` | Team profile cards |
| 7 | **Developer Portal** | `render_developer_view()` | Admin dashboard (devs only) |

### 9.1 Chat View
- Chat-style interface with `st.chat_input` and `st.chat_message` bubbles
- Shows: Answer text, Reasoning Trace (expandable), Sources (expandable with chunk details), References
- Source citations are color-coded: **hybrid** = cyan, **semantic** = green, **keyword** = yellow
- Handles HTTP 413 (request too large) and 401 (auth) errors specifically
- Logs activity to database as "Q&A Agent"

### 9.2 Summary View
- Single paper → direct summary generation
- Multiple papers → paper selection dashboard with numbered cards → individual summaries
- Paper header card shows citation label [N], title, authors, year
- Structured output: Executive Summary, Key Contributions, Methodology, Results, Limitations

### 9.3 Compare View
- Text input for comparison focus (e.g., "Compare methodologies and results")
- Auto-prepends "Compare:" to queries if not already present
- Outputs markdown comparison tables + narrative analysis

### 9.4 Citations View
- **Stats row:** Registered Papers, Papers with DOI, Papers with Year
- **Document Cards:** Per-paper metadata (citation label, title, authors, journal, year, DOI, URL)
- **Formatted Bibliography:** IEEE-style reference list with clickable DOI/URL links

### 9.5 Knowledge Graph View
- Interactive graph using `streamlit-agraph` library
- Stats: Nodes, Edges, Types, Relations
- Node type filtering via multiselect
- Color-coded legend for entity types
- Most connected entities list (top 5 by degree)
- Fallback to text-based display if agraph not installed

### 9.6 Analytics View
- **Overview metrics:** Unique Datasets, Metrics, Methods, Hardware
- **3 sub-tabs:**
  - Comparisons: Plotly metrics table
  - Distributions: Dataset usage + method frequency charts
  - Gap Analysis: Cluster scatter plot, gap descriptions, cluster themes

### 9.7 Sidebar
- **Logo:** "MEDRAG" with subtitle "Healthcare Research Intelligence"
- **User Profile:** Avatar, name, role badge, logout button
- **Upload Papers:** Multi-file PDF uploader (200MB limit)
- **Process Documents:** Button triggers ingestion pipeline
- **Agent Status Grid:** 12 agents with real-time status dots (idle/running/done/error)
- **Corpus Stats:** Documents, Chunks, Entities counts
- **Settings:** Top-K, RRF-K sliders, model info display

---

## 10. Developer Portal

> [!IMPORTANT]
> Access restricted to developer accounts only (checked via `is_developer(email)` against the `developers` table).

### Portal Features

| Tab | Contents |
|-----|----------|
| **Registered Users** | Searchable/filterable table of all users (ID, Name, Email, Role, Joined), CSV export |
| **Agent Usage Logs** | Filterable activity log table (Log ID, User Name, Role, Agent Used, Query, Description, Papers, Timestamp), multi-filter by Agent & Role, CSV export |
| **Developer Team Roster** | Cards for each developer with name, role badge (color-coded), email, access level (Full Admin) |

### Portal Metrics Dashboard
- **Registered Users** count (with Student/Researcher breakdown)
- **Developer Accounts** count
- **Agent Executions** total (from activity_logs table)

---

## 11. Styling & Dark Mode Theme

### Design Tokens (CSS Variables)

| Token | Value | Usage |
|-------|-------|-------|
| `--bg-main` | `#0E1117` | App background |
| `--bg-card` | `#1A1C23` | Card/panel surfaces |
| `--bg-card-hover` | `#22252E` | Card hover state |
| `--cyan` | `#00D2FF` | Primary accent color |
| `--green` | `#34D399` | Success, semantic search |
| `--yellow` | `#FBBF24` | Warning, keyword search |
| `--red` | `#F87171` | Error, unsupported claims |
| `--text-primary` | `#FAFAFA` | Main text |
| `--text-secondary` | `#A0AEC0` | Secondary text |
| `--text-muted` | `#64748B` | Muted/disabled text |
| `--border` | `#2D3748` | Card borders |

### Key CSS Classes

| Class | Purpose |
|-------|---------|
| `.glass-panel` / `.glass-panel-cyan` | Card containers with borders |
| `.metric-card` / `.metric-value` | Stat display cards |
| `.agent-grid` / `.agent-pill` / `.agent-dot` | Sidebar agent status grid |
| `.dot-idle` / `.running` / `.done` / `.error` | Agent status dot colors |
| `.citation-ref` | Inline citation styling (cyan, bold) |
| `.reference-list` | Bibliography formatting |
| `.section-label` | Uppercase section headers |

### Streamlit Config ([config.toml](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/.streamlit/config.toml))

```toml
[theme]
primaryColor = "#00D2FF"
backgroundColor = "#0E1117"
secondaryBackgroundColor = "#1A1C23"
textColor = "#FAFAFA"
font = "sans serif"

[server]
maxUploadSize = 200          # 200MB per file
enableXsrfProtection = true

[browser]
gatherUsageStats = false
```

---

## 12. Evaluation System

The [evaluate.py](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/evaluate.py) module runs automated benchmarks using 10 predefined test queries.

### Evaluation Pipeline

| Step | Function | LLM Calls | Metrics |
|------|----------|-----------|---------|
| 1. Load indexes | `IndexingAgent.load()` | 0 | — |
| 2. Retrieval | `measure_retrieval()` | 0 | Recall@5, MRR (3 modes) |
| 3. Intent accuracy | `measure_intent()` | 10 | LLM vs rule-based accuracy |
| 4. Full pipeline | `measure_pipeline()` | ~9 | Faithfulness, citation precision, relevance, latency |
| 5. Clustering | `measure_silhouette()` | 0 | Optimal k, silhouette score |

### Metrics Computed

| Metric | Description | Method |
|--------|-------------|--------|
| **Recall@5** | Gold keyword hit rate in top-5 chunks | Per retrieval mode (dense, BM25, hybrid) |
| **MRR** | Mean Reciprocal Rank | Per retrieval mode |
| **Intent Accuracy** | Correct intent classification rate | LLM classifier vs expected |
| **Faithfulness** | Claims supported by sources / total claims | ValidationAgent output |
| **Citation Precision** | Correct inline citations / total citations | LLM-as-judge (0.0–1.0) |
| **Answer Relevance** | How relevant the answer is to the query | LLM-as-judge (1–5 scale) |
| **Silhouette Score** | Clustering quality metric | scikit-learn |
| **Latency** | Wall-clock time per query | Timer |

Results saved to `data/evaluation_results.json`.

---

## 13. Configuration Reference

### Environment Variables ([.env](file:///c:/Users/chand/Downloads/Major_Review2/Major_project/Major_project/.env))

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | (required) | Primary Groq API key |
| `GROQ_API_KEY_2` | "" | Fallback key 2 |
| `GROQ_API_KEY_3` | "" | Fallback key 3 |
| `GROQ_API_KEY_4` | "" | Fallback key 4 |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `EMBEDDING_DIM` | `384` | Embedding vector dimension |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model for text generation |
| `LLM_FALLBACK_MODEL` | `qwen/qwen3.8-27b` | Fallback Groq model |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature |
| `LLM_MAX_TOKENS` | `4096` | Max response tokens |
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap tokens between chunks |
| `RRF_K` | `60` | RRF smoothing constant |
| `TOP_K` | `5` | Chunks returned from search |

### Session State Keys

| Key | Type | Description |
|-----|------|-------------|
| `authenticated_user` | dict | Logged-in user info |
| `session_initialized` | bool | Prevents re-cleaning on rerun |
| `orchestrator` | Orchestrator | Pipeline controller instance |
| `citation_registry` | CitationRegistry | Document reference registry |
| `active_tab` | int (0-7) | Current navigation tab |
| `trigger_ingest` | bool | File processing trigger flag |
| `uploaded_files` | list | Uploaded file objects |
| `docs_count` | int | Number of processed documents |
| `chunks_count` | int | Number of generated chunks |
| `entities_count` | int | Number of extracted entities |
| `messages` | list | Chat conversation history |

---

## 14. Technology Stack

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **UI Framework** | Streamlit | ≥1.40.0 | Web application framework |
| **Graph UI** | streamlit-agraph | ≥0.0.45 | Interactive knowledge graph |
| **PDF Extraction** | PyMuPDF (fitz) | ≥1.24.0 | PDF → text parsing |
| **Embeddings** | sentence-transformers | ≥3.0.0 | Semantic embedding (all-MiniLM-L6-v2) |
| **Semantic Search** | faiss-cpu | ≥1.8.0 | Vector similarity search |
| **Keyword Search** | rank-bm25 | ≥0.2.2 | BM25 Okapi ranking |
| **LLM API** | Groq SDK | ≥0.11.0 | LLaMA 3 / GPT-oss-120b inference |
| **Knowledge Graph** | NetworkX | ≥3.3 | Graph data structure + GraphML |
| **Visualization** | Plotly | ≥5.24.0 | Interactive charts |
| **Clustering** | scikit-learn | ≥1.5.0 | K-Means, silhouette scoring |
| **Dimensionality Reduction** | umap-learn | ≥0.5.6 | 2D cluster visualization |
| **NLP** | NLTK | ≥3.9.0 | Sentence tokenization |
| **Data Models** | Pydantic | ≥2.9.0 | Type-safe data classes |
| **Config** | pydantic-settings | ≥2.5.0 | .env file loading |
| **Env Files** | python-dotenv | ≥1.0.1 | Environment variable loading |
| **Scientific Computing** | NumPy | ≥1.26.0 | Array operations |
| **Data Processing** | Pandas | ≥2.2.0 | DataFrames for tables |
| **Database** | SQLite3 | (stdlib) | User accounts + activity logs |
| **Password Hashing** | bcrypt | (implicit) | Secure authentication |
| **Runtime** | Python | 3.11 | Language runtime |

---

> *Generated on 2026-11-23 for the MedRAG Healthcare Research Intelligence System*
