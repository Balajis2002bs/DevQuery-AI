# DevQuery AI Implementation Plan

## 1. Recommended Repository Structure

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
├── ARCHITECTURE.md
├── IMPLEMENTATION_PLAN.md
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

## 2. Phase 1: Foundation and Configuration — ✅ Completed

**Goal:** Establish a consistent development environment and application configuration.

- Validate Python 3.13 and configure the local virtual environment.
- Add environment-based settings for API keys and model providers.
- Define Pydantic settings for models, embeddings, ChromaDB, and application behavior.
- Configure shared logging and constants.
- Create the initial package modules.

**Deliverables:**

- Working local environment.
- `.env.example` file.
- Centralized settings and logging.
- FastAPI health-check endpoint.

**Exit criteria:**

- Dependencies install successfully.
- The application starts without configuration errors.
- Secrets are not committed to source control.

## 3. Phase 2: Documentation Ingestion — ✅ Completed

**Goal:** Build a reusable and traceable documentation ingestion pipeline.

- Maintain source configuration for library, version, URL, and crawl scope.
- Fetch approved documentation with Requests.
- Remove scripts, navigation, and unrelated boilerplate with BeautifulSoup.
- Convert cleaned HTML to Markdown with Markdownify.
- Split content with overlapping LangChain text chunks.
- Attach library, version, URL, section title, content type, and chunk ID metadata.
- Store raw and processed documents separately.

**Deliverables:**

- Source registry.
- Cleaning and Markdown conversion utilities.
- Chunking pipeline.
- Repeatable ingestion command.

**Exit criteria:**

- One library can be ingested independently.
- Re-ingestion does not create duplicate logical records.
- Every chunk contains enough metadata for citation.

## 4. Phase 3: Embeddings and Vector Storage — ✅ Completed

**Goal:** Index processed documentation in ChromaDB.

- Implement a configurable embedding-provider abstraction.
- Generate embeddings for every document chunk.
- Upsert vectors and metadata into ChromaDB.
- Configure persistent local storage.
- Support reindexing and version-specific collections or filters.
- Add storage and similarity retrieval smoke tests.

**Deliverables:**

- Embedding service.
- Persistent ChromaDB integration.
- Index creation and update command.

**Exit criteria:**

- Indexed documents remain available after a restart.
- Library and version filters restrict results correctly.
- The index can be recreated from source documents.

## 5. Phase 4: Retrieval and RAG Generation — ✅ Completed

**Goal:** Implement the core question-answering pipeline.

- Create a LangChain semantic retriever.
- Support library and version metadata filters.
- Retrieve top-K chunks and optionally rerank them.
- Add prompts that require retrieved-context grounding.
- Generate explanations, code examples, and source URLs.
- Provide a fallback for low-confidence or insufficient retrieval.
- Prevent unsupported answers from being presented as facts.

**Deliverables:**

- Retrieval service.
- Context formatting utility.
- Grounded prompt templates.
- RAG chain returning an answer and source list.

**Exit criteria:**

- Answers include relevant source metadata.
- Insufficient context produces a fallback instead of a fabricated answer.
- Example questions retrieve documentation for the correct library.

## 6. Phase 5: API and User Interface — ✅ Completed

**Goal:** Expose the RAG pipeline through FastAPI and Streamlit.

- Add Pydantic request and response schemas.
- Build health, ingestion status, source, and query endpoints.
- Implement optional conversational follow-up state.
- Build a Streamlit chat interface.
- Support library and version filters.
- Display answers, code, source links, and trace information.
- Add consistent provider, retrieval, and validation errors.

**Deliverables:**

- FastAPI application.
- Streamlit interface.
- OpenAPI documentation.

**Exit criteria:**

- A user can submit a query and receive a response in the UI.
- API input is validated and errors are consistent.
- Citations are visible and clickable.

## 7. Phase 6: Evaluation and Quality Improvement — ✅ Completed

**Goal:** Measure retrieval and answer quality before deployment.

- Create a labeled dataset with questions, relevant chunks, and reference answers.
- Calculate Recall@K and Mean Reciprocal Rank.
- Evaluate faithfulness or groundedness.
- Verify citation accuracy and source attribution.
- Execute generated code in a controlled test environment.
- Record retrieval, reranking, generation, and end-to-end latency.

**Deliverables:**

- Evaluation dataset.
- Automated metrics script.
- Baseline and improved retrieval results.

**Exit criteria:**

- Project-specific quality thresholds are met.
- Every metric has a reproducible command.
- Evaluation results are documented.

## 8. Phase 7: Observability and Testing — ✅ Completed

**Goal:** Improve reliability and diagnose failures.

- Add LangSmith tracing for retrieval and generation.
- Write unit tests for cleaning, chunking, metadata, and schemas.
- Add integration tests for FastAPI and ChromaDB.
- Add regression tests for the evaluation dataset.
- Add formatting and linting checks.
- Document setup and local commands.

**Deliverables:**

- Automated test suite.
- LangSmith configuration.
- Development quality commands.

**Exit criteria:**

- Tests pass from a clean environment.
- Critical RAG paths are covered.
- Failed or low-quality retrieval can be traced.

## 9. Phase 8: Containerization and Deployment

**Goal:** Package and deploy the application reproducibly.

- Create a Docker image for FastAPI and optionally Streamlit.
- Provision or persist ChromaDB storage.
- Configure deployment through environment variables.
- Add GitHub Actions for tests and linting.
- Deploy to AWS or another container platform.
- Record the deployed URL and measured performance.

**Deliverables:**

- Docker configuration.
- CI workflow.
- Deployment documentation.
- Final evaluation summary.

**Exit criteria:**

- A clean container build succeeds.
- CI runs on code changes.
- The deployed API or UI is accessible and documented.

## 10. Suggested Implementation Order

1. Settings and health check.
2. One-source ingestion proof of concept.
3. Chunking and ChromaDB indexing.
4. Semantic retrieval.
5. RAG prompt and answer generation.
6. FastAPI endpoint.
7. Streamlit interface.
8. Evaluation dataset and metrics.
9. Filters, reranking, tracing, and fallback handling.
10. Tests, Docker, CI/CD, and deployment.

## 11. Definition of Done

A feature is complete only when it has:

- A documented purpose and configuration.
- Passing unit or integration tests.
- Structured logs or tracing where applicable.
- Source metadata preserved for citations.
- A documented failure mode.
- No committed secrets or local data files.
- Updated setup or usage instructions.
