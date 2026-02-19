# RAG-POC: End-to-End Retrieval-Augmented Generation System

A comprehensive, production-ready RAG (Retrieval-Augmented Generation) system built in Python. This project provides modular components for building robust RAG applications with support for multiple embedding providers, vector databases, and LLM backends.

## Features

### Data Ingestion
- **Multiple Format Support**: PDF, Text, CSV, Web pages
- **Flexible Chunking**: Fixed-size, recursive, sentence-based, and semantic chunking
- **Preprocessing**: Text cleaning, normalization, and PII detection

### Embedding Strategies
- **Multiple Providers**: OpenAI, HuggingFace, Cohere
- **Embedding Strategies**: Single embedding, hybrid (dense + sparse), contextual, late interaction
- **Configurable Dimensions**: Support for various embedding sizes

### Vector Databases
- **ChromaDB**: Local persistent storage
- **FAISS**: High-performance similarity search
- **Pinecone**: Managed vector database
- **Qdrant**: Open-source vector search engine

### RAG Pipeline
- **Dense Retrieval**: Standard vector similarity search
- **Hybrid Retrieval**: Combines dense and sparse (BM25) search
- **Re-ranking**: Two-stage retrieval with cross-encoder re-ranking
- **MMR**: Maximal Marginal Relevance for diverse results

### Model Evaluation
- **Retrieval Metrics**: Precision@K, Recall@K, MRR, NDCG, Hit Rate, MAP
- **Generation Metrics**: BLEU, ROUGE-1/2/L, BERTScore
- **RAG Metrics**: Faithfulness, Answer Relevancy, Context Relevancy, Context Utilization

### Prompt Management
- **Template System**: Variable substitution, conditionals, formatters
- **Version Control**: Track and compare prompt versions
- **A/B Testing**: Compare prompt performance
- **Optimization**: LLM-based prompt improvement

### Guardrails
- **Input Validation**: Length limits, blocked patterns, required content
- **Output Validation**: Content filtering, completeness checks
- **Safety Checks**: Prompt injection detection, jailbreak prevention
- **PII Protection**: Detection and redaction of sensitive information

## Installation

```bash
# Clone the repository
git clone https://github.com/ramachennupati/RAG-POC.git
cd RAG-POC

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
cp .env.example .env
# Edit .env with your API keys
```

## Quick Start

### Basic RAG Pipeline

```python
from src.ingestion import DocumentLoader, TextChunker, ChunkingStrategy
from src.embeddings import EmbeddingFactory
from src.vectordb import VectorStoreFactory
from src.retrieval import RAGPipeline, RAGConfig, DenseRetriever
from src.retrieval.generators import OpenAIGenerator

# 1. Load and chunk documents
loader = DocumentLoader()
documents = loader.load_directory("./data/raw", extensions=[".pdf", ".txt"])

chunker = TextChunker(
    strategy=ChunkingStrategy.RECURSIVE,
    chunk_size=1000,
    chunk_overlap=200
)
chunks = chunker.chunk_documents(documents)

# 2. Create embeddings
embedding_model = EmbeddingFactory.create("openai", model="text-embedding-3-small")

# 3. Store in vector database
vector_store = VectorStoreFactory.create(
    "chroma",
    collection_name="my_documents",
    persist_directory="./data/vectordb"
)

# Add documents with embeddings
texts = [{"content": chunk.content, "metadata": chunk.metadata} for chunk in chunks]
embeddings = embedding_model([chunk.content for chunk in chunks])
vector_store.add_documents(texts, embeddings)

# 4. Create RAG pipeline
retriever = DenseRetriever(
    vector_store=vector_store,
    embedding_model=embedding_model,
    use_mmr=True
)

generator = OpenAIGenerator(model="gpt-4o")

pipeline = RAGPipeline(
    retriever=retriever,
    generator=generator,
    config=RAGConfig(retrieval_k=5, include_sources=True)
)

# 5. Query the system
response = pipeline.query("What are the main topics covered in the documents?")
print(response.answer)
print("Sources:", response.sources)
```

### With Guardrails

```python
from src.guardrails import Guardrail, GuardrailConfig, InputValidator, OutputValidator, PIIDetector

# Configure guardrails
config = GuardrailConfig(
    input_validators=[
        InputValidator(max_length=10000, blocked_patterns=[r"ignore previous"]),
        PIIDetector(redact=True)
    ],
    output_validators=[
        OutputValidator(max_length=50000),
        PIIDetector(redact=True)
    ]
)

guardrail = Guardrail(config)

# Wrap the pipeline
protected_query = guardrail.wrap_pipeline(pipeline.query)

# Safe querying
result = protected_query("What is the summary?")
```

### Evaluation

```python
from src.evaluation import RAGEvaluator, EvaluationDataset

# Load test dataset
dataset = EvaluationDataset.from_json("test_cases.json")

# Create evaluator
evaluator = RAGEvaluator(embedding_model=embedding_model)

# Run evaluation
report = evaluator.evaluate_dataset(dataset, pipeline)

print(f"Average Faithfulness: {report.avg_rag_metrics['faithfulness']:.3f}")
print(f"Average Answer Relevancy: {report.avg_rag_metrics['answer_relevancy']:.3f}")
print(f"Average Latency: {report.avg_latency_ms:.2f}ms")
```

## Project Structure

```
RAG-POC/
├── src/
│   ├── ingestion/          # Data loading and chunking
│   │   ├── loaders.py      # PDF, text, web, CSV loaders
│   │   ├── chunking.py     # Chunking strategies
│   │   └── preprocessor.py # Text preprocessing
│   │
│   ├── embeddings/         # Embedding generation
│   │   ├── embedding_models.py  # OpenAI, HuggingFace, Cohere
│   │   └── strategies.py   # Single, hybrid, contextual embeddings
│   │
│   ├── vectordb/           # Vector storage
│   │   ├── base.py         # Abstract interface
│   │   ├── chroma_store.py # ChromaDB implementation
│   │   ├── faiss_store.py  # FAISS implementation
│   │   ├── pinecone_store.py  # Pinecone implementation
│   │   └── qdrant_store.py # Qdrant implementation
│   │
│   ├── retrieval/          # RAG pipeline
│   │   ├── retriever.py    # Dense, hybrid, reranking retrievers
│   │   ├── generators.py   # OpenAI, Anthropic, local LLM generators
│   │   └── rag_pipeline.py # Main pipeline orchestration
│   │
│   ├── evaluation/         # Quality evaluation
│   │   ├── metrics.py      # Retrieval and generation metrics
│   │   ├── evaluator.py    # RAG evaluator
│   │   └── dataset.py      # Test dataset management
│   │
│   ├── prompts/            # Prompt management
│   │   ├── template.py     # Prompt templates
│   │   ├── manager.py      # Version control
│   │   └── optimizer.py    # Prompt optimization
│   │
│   ├── guardrails/         # Safety and validation
│   │   ├── validators.py   # Input/output validators
│   │   ├── guardrail.py    # Main guardrail orchestration
│   │   └── safety.py       # Safety checking
│   │
│   └── utils/              # Utilities
│       ├── helpers.py      # Helper functions
│       └── logging.py      # Structured logging
│
├── config/
│   └── config.yaml         # Configuration file
│
├── data/
│   ├── raw/                # Raw input documents
│   └── processed/          # Processed data
│
├── tests/                  # Test suite
├── notebooks/              # Jupyter notebooks
├── requirements.txt        # Dependencies
└── README.md
```

## Configuration

Edit `config/config.yaml` to customize the system:

```yaml
embeddings:
  provider: "openai"
  model: "text-embedding-3-small"

vector_store:
  provider: "chroma"
  persist_directory: "./data/vectordb"

llm:
  provider: "openai"
  model: "gpt-4o"
  temperature: 0.7

retrieval:
  k: 5
  use_mmr: true

guardrails:
  enabled: true
  input:
    block_prompt_injection: true
```

## API Keys

Set your API keys in `.env`:

```bash
OPENAI_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here  # Optional
PINECONE_API_KEY=your-key-here   # If using Pinecone
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- LangChain for inspiration on document loaders and chunking
- Sentence Transformers for embedding models
- ChromaDB, FAISS, Pinecone, and Qdrant teams for vector databases
