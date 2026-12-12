# DevQuery AI Architecture

## 1. Overview

DevQuery AI is a documentation-focused Retrieval-Augmented Generation (RAG) system. It separates the offline documentation ingestion pipeline from the online query pipeline so documentation updates do not require retraining or changing the application code.

```mermaid
flowchart LR
    subgraph Sources[Documentation Sources]
        D1[Official Library Documentation]
    end

    subgraph Ingestion[Offline Ingestion Pipeline]
        I1[Loader / Scraper]
        I2[HTML Cleaning and Markdown Conversion]
        I3[Chunking and Metadata Extraction]
        I4[Embedding Model]
        I1 --> I2 --> I3 --> I4
    end

    subgraph Storage[Knowledge Store]
        V[(ChromaDB Vector Store)]
        M[(Chunk Metadata)]
    end

    subgraph Query[Online Query Pipeline]
        U[User Query]
        UI[FastAPI or Streamlit Interface]
        R[Retriever and Metadata Filters]
        RR[Reranker]
        P[Context Prompt Builder]
        L[LLM]
        A[Answer, Code, and Citations]

        U --> UI --> R
        R --> RR --> P
        P --> L --> A
    end

    D1 --> I1
    I4 --> V
    I3 --> M
    V --> R
    M --> R
```

## 2. Architecture Components

| Component | Responsibility | Technology |
| --- | --- | --- |
| Documentation sources | Supply official, versioned technical content | Python, Pandas, NumPy, Scikit-learn, PyTorch, LangChain, ChromaDB, FAISS, LangGraph, LangSmith, and FastAPI docs |
| Loader | Fetch documentation pages within an approved source scope | Requests |
| Cleaner | Remove navigation, scripts, and unrelated boilerplate | BeautifulSoup |
| Converter | Normalize HTML into readable Markdown | Markdownify |
| Chunker | Split content into context-preserving retrieval units | LangChain text splitters |
| Metadata processor | Attach traceability and filtering information | Python dictionaries or Pydantic models |
| Embedding model | Convert text and queries into vectors | Hugging Face or hosted embedding API |
| Vector store | Store vectors and perform similarity search | ChromaDB |
| Retriever | Apply semantic search and metadata filters | LangChain retriever |
| Reranker | Improve ordering and remove weak retrieved context | Optional cross-encoder or hosted reranker |
| Prompt builder | Combine the question and retrieved evidence | LangChain prompts |
| Language model | Generate grounded answers and code examples | Hosted or local LLM |
| API | Validate requests and serve RAG responses | FastAPI |
| Interface | Provide the interactive developer experience | Streamlit |
| Observability | Trace retrieval and generation | LangSmith |

## 3. Ingestion Architecture

```mermaid
sequenceDiagram
    participant Scheduler
    participant Loader
    participant Cleaner
    participant Chunker
    participant Embedder
    participant ChromaDB

    Scheduler->>Loader: Start source ingestion
    Loader->>Cleaner: Fetch HTML
    Cleaner->>Chunker: Return cleaned Markdown
    Chunker->>Chunker: Split text and attach metadata
    Chunker->>Embedder: Send document chunks
    Embedder->>ChromaDB: Upsert vectors and metadata
```

### 3.1 Ingestion Steps

1. Read a source configuration containing the library, version, URLs, and crawl scope.
2. Fetch approved documentation pages.
3. Remove navigation, scripts, advertisements, and other non-documentation content.
4. Convert HTML to Markdown.
5. Split text using overlapping chunks while retaining section headings.
6. Attach source URL, library, version, section title, and content type.
7. Generate embeddings and upsert chunks into ChromaDB.
8. Record ingestion status and skip or replace unchanged documents where possible.

## 4. Query Architecture

```mermaid
sequenceDiagram
    participant User
    participant Interface
    participant API
    participant Retriever
    participant ChromaDB
    participant Reranker
    participant LLM

    User->>Interface: Ask a technical question
    Interface->>API: Send question and filters
    API->>Retriever: Convert query and search
    Retriever->>ChromaDB: Similarity search
    ChromaDB-->>Retriever: Candidate document chunks
    Retriever->>Reranker: Rank candidates
    Reranker-->>API: Relevant chunks
    API->>LLM: Question plus grounded context
    LLM-->>API: Answer, code, and citations
    API-->>Interface: Structured response
```

### 4.1 Query Steps

1. Accept a question and optional library or version filters.
2. Convert the question into an embedding.
3. Search ChromaDB for the most relevant chunks.
4. Apply metadata filters to restrict candidates to the requested library or version.
5. Rerank candidates when reranking is enabled.
6. Format selected chunks and instructions into a grounded prompt.
7. Generate an answer containing explanation, code, and source URLs.
8. Return a fallback response when relevant evidence is insufficient.

## 5. Core Data Model

| Field | Description |
| --- | --- |
| `chunk_id` | Stable unique chunk identifier |
| `text` | Cleaned documentation text |
| `library` | Library or framework name |
| `version` | Documentation or package version |
| `source_url` | Official documentation URL |
| `section_title` | Heading or section name |
| `content_type` | API reference, guide, example, or concept |
| `embedding` | Vector representation stored in ChromaDB |

## 6. API Design

### Planned endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Verify service availability |
| `POST` | `/ingest` | Start or refresh documentation ingestion |
| `POST` | `/query` | Submit a question and receive a grounded answer |
| `GET` | `/sources` | List indexed libraries and versions |

A query response should include:

- Generated answer
- Optional code example
- Source URLs and section titles
- Retrieved chunk IDs
- Retrieval and generation metadata
- An indication when context was insufficient

## 7. Processing Boundaries

- **Offline ingestion:** Triggered by an index command or scheduled job.
- **Online retrieval:** Executes for every user query and must prioritize low latency.
- **Grounding boundary:** The model must not invent documentation not present in retrieved context.
- **Citation boundary:** Every citation should point to an official source URL.
- **Version boundary:** Library and version metadata should be available for filtering.
- **Deployment boundary:** ChromaDB should use persistent storage or a provisioned volume.

## 8. Security and Operational Considerations

- Store API keys and provider credentials in environment variables.
- Validate request sizes and response timeouts.
- Avoid logging secrets or complete private prompts.
- Define ingestion allowlists to limit crawling to official documentation.
- Add provider, storage, and model health checks.
- Use LangSmith or an equivalent tracing system for debugging and evaluation.
- Containerize FastAPI and optionally Streamlit for reproducible deployment.
