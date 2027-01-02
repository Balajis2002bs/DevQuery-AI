# DevQuery AI

> An intelligent technical documentation assistant powered by Retrieval-Augmented Generation (RAG).

**Project status:** Phase 7 ✅ complete; API, UI, evaluation, and observability available

## Development Setup

This project uses `uv` for Python environment and dependency management.

```powershell
# Create/sync the Python 3.13 environment and development dependencies
uv sync --group dev

# Copy the local configuration template
Copy-Item .env.example .env

# Run the FastAPI application
uv run devquery-ai

# Run tests
uv run pytest

# Run lint checks
uv run ruff check .

# Generate the 50-questions-per-library evaluation dataset
.venv\Scripts\python.exe -m devquery_ai.evaluation.dataset

# Test retrieval across every evaluation question
.venv\Scripts\python.exe -m devquery_ai.evaluation.runner

# Test complete RAG generation across every evaluation question
.venv\Scripts\python.exe -m devquery_ai.evaluation.runner --rag-all

# Ingest all configured documentation sources
uv run devquery-ingest

# Ingest one source by library name
uv run devquery-ingest --source Python

# Build or update the persistent ChromaDB index
uv run devquery-index

# Delete and recreate the index from processed chunks
uv run devquery-index --recreate

# Start the Streamlit chat interface (after starting FastAPI)
uv run devquery-ui
```

API documentation is available at `http://127.0.0.1:8000/docs` while the server is running. The health endpoint is available at `http://127.0.0.1:8000/health`.

### LangSmith tracing

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in `.env` to trace retrieval, reranking, prompt construction, model calls, and RAG fallbacks. Leave tracing disabled in local or CI environments where no LangSmith key is configured. Traces include structured retrieval and generation logs for low-confidence and insufficient-context outcomes.

### OpenRouter setup

Create `.env` from `.env.example`, then configure hosted models:

```dotenv
LLM_PROVIDER=openrouter
LLM_MODEL=openai/gpt-4o-mini
EMBEDDING_PROVIDER=openrouter
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

Never commit `.env`. Recreate the index whenever the embedding model or dimensions change:

```powershell
uv run devquery-index --recreate
```

The embedding client enables `check_embedding_ctx_length=True`, so LangChain validates and chunks embeddings at the configured `embedding_ctx_length` (8191 tokens by default).

### Phase 3 verified index run

```text
$ uv run devquery-index --recreate
Indexed 223 chunks into E:\DevQuery_ai\data\chroma (collection: devquery_docs)
```

Collection metadata after the run:

```json
{
  "embedding_provider": "openrouter",
  "embedding_model": "openai/text-embedding-3-small",
  "embedding_dimensions": 1536,
  "hnsw:space": "cosine"
}
```

Pandas-filtered smoke test returned results from `https://pandas.pydata.org/docs/user_guide/missing_data.html` for the query “missing values in a dataframe”.

`pyproject.toml` and `uv.lock` are the primary dependency sources. `requirements.txt` is generated from uv for compatibility with tools that require it:

```powershell
uv export --no-dev --format requirements-txt --no-hashes --output-file requirements.txt
```

## Project Documentation

- [Detailed system architecture](ARCHITECTURE.md)
- [Detailed implementation plan](IMPLEMENTATION_PLAN.md)

## 1. Problem Statement

Developers, data scientists, and AI/ML engineers frequently refer to technical documentation to understand library functionalities, identify suitable methods, resolve implementation challenges, and find relevant code examples.

Navigating extensive documentation across multiple libraries is time-consuming. Traditional keyword-based search may fail to understand the contextual intent of technical questions, while general-purpose large language models may generate outdated, inaccurate, or hallucinated code.

DevQuery AI aims to address these challenges by developing a RAG-based technical documentation assistant that retrieves relevant information from official documentation and generates accurate, context-aware, source-backed technical responses and code examples.

## 2. Project Objectives

- Reduce the time spent searching technical documentation.
- Enable natural language queries across multiple libraries.
- Generate relevant code snippets and implementation explanations.
- Reduce hallucinations through retrieval-grounded generation.
- Provide source citations and version-aware responses.
- Evaluate retrieval quality, response accuracy, and latency.

## 3. Proposed Documentation Coverage

| Category | Libraries |
| --- | --- |
| Python development | Python, FastAPI, pytest, Requests, Pydantic, SQLAlchemy, Jupyter, Streamlit |
| Data analysis | Pandas, NumPy, SciPy, Matplotlib, Seaborn, Statsmodels |
| Machine learning | Scikit-learn |
| Deep learning | PyTorch, TensorFlow |
| Generative AI | Transformers, LangChain, LangGraph, LangSmith |
| Vector search | ChromaDB, FAISS |

## 4. System Architecture

> Detailed reference: [ARCHITECTURE.md](ARCHITECTURE.md)

DevQuery AI uses a modular Retrieval-Augmented Generation (RAG) architecture. The system separates documentation ingestion from the query pipeline so that source data can be updated independently of the application and language model.

```mermaid
flowchart LR
    subgraph Sources[Documentation Sources]
        D1[Official Library Docs]
    end

    subgraph Ingestion[Offline Ingestion Pipeline]
        I1[Web Loader / Scraper]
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
        Q[FastAPI or Streamlit Interface]
        R[Retriever and Metadata Filters]
        RR[Reranker]
        P[Context Prompt Builder]
        L[LLM]
        A[Answer with Code and Citations]

        U --> Q --> R
        R --> RR --> P
        P --> L --> A
    end

    D1 --> I1
    I4 --> V
    I3 --> M
    V --> R
    M --> R
```

### 4.1 Architecture Components

| Layer | Responsibility | Proposed implementation |
| --- | --- | --- |
| Documentation sources | Provide official, versioned technical content | Python, Pandas, NumPy, Scikit-learn, PyTorch, LangChain, ChromaDB, FAISS, LangGraph, LangSmith, and FastAPI documentation |
| Ingestion and cleaning | Fetch pages, remove navigation and boilerplate, normalize text | Requests, BeautifulSoup, and Markdownify |
| Chunking | Split documents into context-preserving retrieval units | LangChain text splitters with overlapping chunks |
| Metadata | Preserve source traceability and enable filtering | Library name, source URL, section title, documentation version, and content type |
| Embeddings | Convert text chunks and queries into semantic vectors | Hugging Face or hosted embedding model |
| Vector store | Perform similarity search over embedded documentation | ChromaDB |
| Retrieval | Select relevant chunks using metadata and semantic search | LangChain retriever; optional hybrid search and reranking |
| Generation | Produce an answer grounded in retrieved context | LangChain prompt and retrieval chains with a hosted or local LLM |
| API and UI | Accept questions, maintain conversations, and return citations | FastAPI backend and Streamlit interface |
| Observability | Trace, debug, and evaluate retrieval and generation | LangSmith |

### 4.2 Data Flow

#### Ingestion flow

1. Documentation URLs are collected and fetched from approved official sources.
2. HTML is cleaned and converted into structured Markdown.
3. Pages are split into overlapping chunks while retaining headings and source metadata.
4. Each chunk is converted into an embedding and stored in ChromaDB.
5. Source metadata and the vector index are preserved for filtering and citation generation.

#### Query flow

1. A user submits a natural-language question from the Streamlit UI or FastAPI endpoint.
2. The application applies optional library and version filters.
3. The retriever converts the question into an embedding and searches ChromaDB for relevant chunks.
4. Optional reranking improves the result ordering and removes low-confidence context.
5. Retrieved chunks are added to a prompt with instructions to answer only from the provided context.
6. The LLM generates the response, executable code, and source citations.
7. The response and evaluation trace are returned to the user and optionally recorded in LangSmith.

### 4.3 Core Data Model

A documentation chunk should contain:

| Field | Description |
| --- | --- |
| `chunk_id` | Unique identifier for the indexed chunk |
| `text` | Cleaned documentation text |
| `library` | Library or framework name |
| `version` | Documentation or package version |
| `source_url` | Official documentation URL |
| `section_title` | Heading or section name |
| `content_type` | Example, API reference, guide, or concept |
| `embedding` | Vector representation stored in ChromaDB |

### 4.4 Processing Boundaries

- **Offline ingestion:** Scheduled or manually triggered when documentation changes.
- **Online retrieval:** Executed for each user query and optimized for low latency.
- **Generation guardrail:** The model should indicate when retrieved context is insufficient instead of inventing an answer.
- **Traceability:** Every response should include the source URL and relevant section used for generation.
- **Deployment:** The FastAPI service can run behind a container with ChromaDB persisted on a mounted volume or managed storage.

## 5. Functional Requirements

- Multi-library documentation ingestion and indexing.
- Semantic search and metadata-based filtering.
- Technical question answering and code generation.
- Source citations linking to official documentation.
- Conversational follow-up questions.
- Library and version filtering.
- Graceful handling of unsupported or insufficiently grounded questions.

## 6. Proposed Technology Stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| RAG orchestration | LangChain |
| Embeddings | Hugging Face or hosted embedding API |
| Vector database | ChromaDB |
| Language model | Hosted or local LLM (to be selected) |
| Backend | FastAPI |
| Frontend | Streamlit |
| Observability | LangSmith |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Deployment | AWS (optional) |

## 7. Example Use Cases

| User query | Expected response |
| --- | --- |
| How do I add documents to ChromaDB? | Python code, explanation, and official source |
| How do I handle missing values in Pandas? | Relevant methods and examples |
| How do I create conditional edges in LangGraph? | Implementation guidance and citations |
| How do I trace a RAG pipeline using LangSmith? | Configuration steps and code |
| How do I build a neural network using PyTorch? | Example model and explanation |

## 8. Evaluation Strategy

| Metric | Purpose |
| --- | --- |
| Recall@K | Measure retrieval of relevant documents |
| MRR | Measure ranking of the first relevant result |
| Faithfulness | Assess whether answers are supported by retrieved context |
| Answer correctness | Compare responses against verified reference answers |
| Citation accuracy | Verify that cited sources support claims |
| Code validity | Test executable examples in a controlled environment |
| Response latency | Measure end-to-end response time |

## 9. Implementation Plan

> Detailed reference: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)

### 9.1 Recommended Repository Structure

```text
DevQuery_ai/
├── src/devquery_ai/
│   ├── config/
│   │   └── settings.py
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── cleaner.py
│   │   ├── chunker.py
│   │   └── indexer.py
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── retriever.py
│   │   └── reranker.py
│   ├── generation/
│   │   ├── prompts.py
│   │   └── rag_chain.py
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── evaluation/
│   │   ├── dataset.py
│   │   └── metrics.py
│   └── ui/
│       └── app.py
├── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

### 9.2 Phase 1: Foundation and Configuration

**Goal:** Establish a consistent development environment and application configuration.

- Validate Python 3.13 and configure the virtual environment.
- Add environment-based settings for API keys and model providers.
- Define Pydantic settings for model, embedding, ChromaDB, and application options.
- Configure logging and a small set of shared constants.
- Create the initial `src/devquery_ai` package modules.

**Deliverables:**

- Working local environment.
- `.env.example` file.
- Centralized settings and logging.
- Basic FastAPI health-check endpoint.

**Exit criteria:**

- Dependencies install successfully.
- The application starts without configuration errors.
- Secrets are never committed to source control.

### 9.3 Phase 2: Documentation Ingestion

**Goal:** Create a reusable, traceable documentation ingestion pipeline.

- Maintain a source configuration containing library name, version, documentation URL, and crawl scope.
- Fetch approved documentation pages using Requests.
- Remove navigation, scripts, ads, and unrelated boilerplate with BeautifulSoup.
- Convert cleaned HTML to Markdown using Markdownify.
- Split content with LangChain text splitters and overlap between adjacent chunks.
- Attach library, version, URL, section title, content type, and chunk ID metadata.
- Store raw and processed documents separately for debugging and re-ingestion.

**Deliverables:**

- Source registry.
- HTML cleaning and Markdown conversion utilities.
- Chunking pipeline.
- Repeatable ingestion script or CLI command.

**Exit criteria:**

- Each selected library can be ingested independently.
- Re-running ingestion does not create duplicate logical documents.
- Every chunk contains enough metadata for source citation.

### 9.4 Phase 3: Embeddings and Vector Storage

**Goal:** Index processed documentation in ChromaDB.

- Implement a configurable embedding-provider abstraction.
- Create embeddings for each document chunk.
- Upsert chunks and metadata into ChromaDB.
- Define a persistent local ChromaDB directory.
- Support reindexing and version-specific collections or filters.
- Add smoke tests to verify storage and similarity retrieval.

**Deliverables:**

- Embedding service.
- Persistent ChromaDB integration.
- Index creation and update command.

**Exit criteria:**

- Documents are retrievable after application restart.
- Metadata filters restrict results correctly by library and version.
- The index can be recreated without source code changes.

### 9.5 Phase 4: Retrieval and RAG Generation

**Goal:** Implement the core question-answering pipeline.

- Create a LangChain retriever with semantic search.
- Support optional metadata filters for library and version.
- Retrieve top-K chunks and optionally rerank them.
- Design prompts that require answers to use retrieved context.
- Generate explanations, code examples, and source URLs.
- Add fallback behavior when retrieval confidence is low.
- Prevent unsupported claims and clearly identify missing information.

**Deliverables:**

- Retrieval service.
- Context formatting utility.
- Prompt templates.
- RAG chain returning an answer and source list.

**Exit criteria:**

- Answers include at least the relevant source metadata.
- Insufficient context produces a grounded fallback instead of a fabricated answer.
- Core example questions retrieve the appropriate library documentation.

### 9.6 Phase 5: API and User Interface

**Goal:** Expose the RAG pipeline through an application interface.

- Build FastAPI request and response models.
- Add endpoints for health checks, indexing status, and question answering.
- Implement conversation state if follow-up questions are included.
- Build a Streamlit interface for natural-language queries.
- Support library and version filters in the UI.
- Display generated answers, code, source links, and trace information.
- Return clear error responses for provider, retrieval, and validation failures.

**Deliverables:**

- FastAPI application.
- Streamlit interface.
- API documentation through OpenAPI.

**Exit criteria:**

- A user can submit a query and receive an answer through the UI.
- API inputs are validated and errors are returned consistently.
- Source links are visible and clickable.

### 9.7 Phase 6: Evaluation and Quality Improvement

**Goal:** Measure retrieval and answer quality before deployment.

- Create a labeled evaluation dataset with questions, relevant chunks, and reference answers.
- Calculate Recall@K and Mean Reciprocal Rank.
- Use a faithfulness or groundedness judge to detect unsupported statements.
- Verify citation accuracy and source attribution.
- Execute generated code examples in a controlled test environment.
- Record latency by ingestion, retrieval, reranking, and generation stage.

**Deliverables:**

- Evaluation dataset.
- Automated metrics script.
- Baseline and improved retrieval results.

**Exit criteria:**

- The system meets project-specific retrieval and accuracy thresholds.
- Every metric includes a reproducible evaluation command.
- Evaluation results are documented in the README or reports directory.

### 9.8 Phase 7: Observability and Testing

**Goal:** Improve reliability and diagnose failures.

- Add LangSmith tracing for prompts, retrieval calls, and model responses.
- Add unit tests for cleaning, chunking, metadata, retrieval, and schemas.
- Add integration tests for FastAPI and ChromaDB.
- Add an evaluation test set for regression checks.
- Apply formatting and linting in the development workflow.
- Document environment setup and local commands.

**Deliverables:**

- Automated test suite.
- LangSmith configuration.
- Development quality commands.

**Exit criteria:**

- Tests run successfully from a clean environment.
- Critical ingestion and RAG paths are covered.
- Traces identify failed or low-quality retrieval results.

### 9.9 Phase 8: Containerization and Deployment

**Goal:** Package and deploy the application consistently.

- Add a Docker image for the FastAPI service and, optionally, the Streamlit UI.
- Persist or provision ChromaDB storage.
- Add environment-variable configuration for deployment.
- Configure GitHub Actions for tests and lint checks.
- Deploy to a selected platform such as AWS or a container service.
- Record production URL, model provider, and measured performance.

**Deliverables:**

- Docker configuration.
- CI workflow.
- Deployment documentation.
- Final evaluation summary.

**Exit criteria:**

- A clean container build succeeds.
- CI runs tests on code changes.
- The deployed API or UI is accessible and documented.

### 9.10 Suggested Implementation Order

1. Settings and health check.
2. One documentation source ingestion proof of concept.
3. Chunking and ChromaDB indexing.
4. Basic semantic retrieval.
5. RAG prompt and answer generation.
6. FastAPI endpoint.
7. Streamlit interface.
8. Evaluation dataset and metrics.
9. Filters, reranking, tracing, and fallback handling.
10. Tests, Docker, CI/CD, and deployment.

### 9.11 Definition of Done

A feature is complete only when it has:

- A documented purpose and configuration.
- Passing unit or integration tests.
- Structured logs or tracing where applicable.
- Source metadata preserved for citations.
- A documented failure mode.
- No committed secrets or local data files.
- Updated README setup or usage instructions.

## 10. Expected Outcome

A developer-focused AI assistant that enables users to retrieve relevant technical knowledge, understand library functionalities, and obtain source-backed code examples through a single conversational interface.

The project aims to demonstrate practical skills in RAG architecture, information retrieval, prompt engineering, vector databases, LLM evaluation, API development, testing, and deployment.

## 11. Limitations

- Answer quality depends on documentation coverage and retrieval quality.
- Documentation must be refreshed to reflect library updates.
- Generated code may require verification against the user's installed library version.
- Performance and accuracy claims will be reported only after evaluation.

## Author

**Balaji Sudhakar**

GitHub: https://github.com/Balajis2002bs/

## 10. Docker Deployment

Build and run both services with Docker Compose:

```bash
docker compose up --build
```

- FastAPI: http://localhost:8000
- Streamlit: http://localhost:8501
- API documentation: http://localhost:8000/docs

The host `data/` directory is mounted into the containers for persistent ChromaDB storage. Configure hosted providers through `.env` or shell environment variables:

```bash
OPENROUTER_API_KEY=your-key
LLM_MODEL=google/gemma-4-26b-a4b-it:free
EMBEDDING_PROVIDER=hash
```

Stop the containers:

```bash
docker compose down
```
