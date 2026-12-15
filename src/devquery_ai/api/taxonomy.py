LIBRARY_TAXONOMY: dict[str, list[str]] = {
    "Python": ["Core language", "Standard library", "Data types", "Functions", "Classes", "Modules", "venv", "Typing", "Asyncio", "Testing"],
    "Pandas": ["DataFrame", "Series", "GroupBy", "Missing data handling", "Window functions", "Merge and join", "Input/output APIs", "Indexing", "Reshaping", "Time series"],
    "NumPy": ["ndarray", "Array creation", "Indexing", "Broadcasting", "Linear algebra", "Random", "Universal functions", "Statistics", "File I/O"],
    "SciPy": ["Integration", "Optimization", "Linear algebra", "Statistics", "Signal processing", "Sparse matrices", "Spatial data", "Interpolation"],
    "Matplotlib": ["Pyplot", "Axes", "Figures", "Line plots", "Scatter plots", "Bar charts", "Subplots", "Annotations", "Colormaps", "Saving figures"],
    "Seaborn": ["Relational plots", "Distribution plots", "Categorical plots", "Regression plots", "Multi-grid plots", "Themes", "Palettes", "Styling"],
    "Statsmodels": ["OLS", "GLS", "Time series", "Mixed models", "Generalized linear models", "Discrete models", "Robust models", "Diagnostics"],
    "Scikit-learn": ["sklearn.preprocessing", "sklearn.model_selection", "sklearn.metrics", "sklearn.metrics.pairwise", "sklearn.linear_model", "sklearn.ensemble", "sklearn.cluster", "sklearn.pipeline", "sklearn.decomposition", "sklearn.feature_selection"],
    "PyTorch": ["torch", "torch.nn", "torch.optim", "torch.autograd", "torch.utils.data", "torch.nn.functional", "torch.cuda", "torchvision", "Distributed training", "Serialization"],
    "TensorFlow": ["tf.keras", "tf.data", "tf.nn", "tf.linalg", "tf.train", "tf.saved_model", "tf.distribute", "tf.debugging", "tf.image", "tf.io"],
    "Transformers": ["Transformers", "Pipeline", "Pretrained models", "Tokenizers", "Datasets", "Trainer", "TrainingArguments", "PEFT", "Generation", "Model outputs"],
    "LangChain": ["langchain_core", "langchain_community", "langchain_text_splitters", "Document loaders", "Embeddings", "Retrievers", "Vector stores", "Prompt templates", "Output parsers", "Chains and tools"],
    "LangGraph": ["StateGraph", "Nodes", "Edges", "State", "Checkpointers", "Memory", "Tools", "Human-in-the-loop", "Streaming", "Multi-agent workflows"],
    "LangSmith": ["Tracing", "Datasets", "Evaluations", "Prompts", "Annotation", "Experiments", "Projects", "Monitoring"],
    "ChromaDB": ["Collection configuration", "Distance metrics", "Cosine similarity", "Euclidean distance", "Inner product", "Embedding functions", "Metadata filtering", "Collection management", "Persistent clients", "Query and retrieval APIs"],
    "FAISS": ["IndexFlat", "IndexIVF", "IndexHNSW", "IndexPQ", "Similarity search", "Range search", "Index persistence", "GPU indexes", "Product quantization"],
    "FastAPI": ["Path operations", "Path parameters", "Query parameters", "Request bodies", "Response models", "Dependencies", "Middleware", "Authentication", "Background tasks", "Streaming responses"],
    "pytest": ["Fixtures", "Assertions", "Parametrization", "Markers", "Plugins", "Mocks", "Temporary files", "Test discovery", "CLI options", "Configuration"],
    "Requests": ["requests.get", "requests.post", "Session", "Headers", "Parameters", "Authentication", "Timeouts", "Proxies", "Streaming", "Error handling"],
    "Pydantic": ["BaseModel", "Fields", "Validators", "Computed fields", "Serialization", "Aliases", "Settings", "Type adapters", "JSON schema", "Strict mode"],
    "SQLAlchemy": ["Engine", "Connection", "ORM", "Session", "Declarative models", "Queries", "Transactions", "Relationships", "Pooling", "Migrations"],
    "Jupyter": ["Notebooks", "Kernels", "Magics", "Widgets", "Notebook UI", "Extensions", "Export", "Debugging", "IPython", "File management"],
    "Streamlit": ["Widgets", "Data display", "Charts", "Layouts", "Forms", "Chat", "Session state", "Caching", "Multipage apps", "Configuration"],
}


def get_sublibraries(library: str) -> list[str]:
    return LIBRARY_TAXONOMY.get(library, ["Getting started", "Core APIs", "Examples", "Configuration", "Troubleshooting"])
