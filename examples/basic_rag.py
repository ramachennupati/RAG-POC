"""
Basic RAG Example

Demonstrates a simple RAG pipeline with document loading,
embedding, storage, and query.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from src.ingestion import DocumentLoader, TextChunker, ChunkingStrategy
from src.embeddings import EmbeddingFactory
from src.vectordb import VectorStoreFactory
from src.retrieval import RAGPipeline, RAGConfig, DenseRetriever
from src.retrieval.generators import OpenAIGenerator


def main():
    print("=== Basic RAG Example ===\n")

    # 1. Load documents
    print("1. Loading documents...")
    loader = DocumentLoader()

    # For demo, create a sample document
    sample_text = """
    Retrieval-Augmented Generation (RAG) is a technique that combines the power of
    large language models with external knowledge retrieval. RAG systems first retrieve
    relevant documents from a knowledge base, then use this context to generate more
    accurate and grounded responses.

    Key components of a RAG system include:
    - Document ingestion and chunking
    - Embedding generation for semantic search
    - Vector database for efficient similarity search
    - A retrieval mechanism to find relevant context
    - A language model for response generation

    RAG helps reduce hallucinations by grounding responses in actual documents,
    and allows updating knowledge without retraining the model.
    """

    # Create a simple document
    from src.ingestion.loaders import Document
    documents = [Document(content=sample_text, metadata={"source": "demo"})]

    # 2. Chunk documents
    print("2. Chunking documents...")
    chunker = TextChunker(
        strategy=ChunkingStrategy.RECURSIVE,
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = chunker.chunk_documents(documents)
    print(f"   Created {len(chunks)} chunks")

    # 3. Create embeddings
    print("3. Creating embeddings...")
    try:
        embedding_model = EmbeddingFactory.create(
            "openai",
            model="text-embedding-3-small"
        )
    except ValueError as e:
        print(f"   Error: {e}")
        print("   Please set OPENAI_API_KEY in your .env file")
        return

    # 4. Store in vector database
    print("4. Storing in vector database...")
    vector_store = VectorStoreFactory.create(
        "chroma",
        collection_name="demo_collection"
    )

    # Prepare documents and embeddings
    texts = [{"content": chunk.content, "metadata": chunk.metadata} for chunk in chunks]
    embeddings = embedding_model([chunk.content for chunk in chunks])
    ids = vector_store.add_documents(texts, embeddings)
    print(f"   Stored {len(ids)} documents")

    # 5. Create RAG pipeline
    print("5. Setting up RAG pipeline...")
    retriever = DenseRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        similarity_threshold=0.3
    )

    generator = OpenAIGenerator(
        model="gpt-4o-mini",
        temperature=0.7
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        generator=generator,
        config=RAGConfig(
            retrieval_k=3,
            include_sources=True
        )
    )

    # 6. Query the system
    print("\n6. Querying the system...\n")

    questions = [
        "What is RAG?",
        "What are the key components of a RAG system?",
        "How does RAG help reduce hallucinations?"
    ]

    for question in questions:
        print(f"Q: {question}")
        response = pipeline.query(question)
        print(f"A: {response.answer}\n")

    print("=== Demo Complete ===")


if __name__ == "__main__":
    main()
