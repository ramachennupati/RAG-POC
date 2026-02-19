"""
RAG Pipeline Module

Main orchestration for the RAG system.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
from enum import Enum

from .retriever import Retriever, RetrievalResult
from .generators import LLMGenerator, GenerationResult
from ..vectordb.base import SearchResult


class RAGMode(Enum):
    """RAG operation modes."""
    SIMPLE = "simple"           # Basic retrieve and generate
    ITERATIVE = "iterative"     # Multi-step retrieval
    AGENTIC = "agentic"         # Agent-based with tool use


@dataclass
class RAGConfig:
    """Configuration for RAG pipeline."""
    retrieval_k: int = 5
    context_max_tokens: int = 4000
    include_sources: bool = True
    mode: RAGMode = RAGMode.SIMPLE
    max_iterations: int = 3
    relevance_threshold: float = 0.5
    deduplicate_context: bool = True


@dataclass
class RAGResponse:
    """Response from RAG pipeline."""
    answer: str
    sources: List[Dict[str, Any]]
    retrieval_result: RetrievalResult
    generation_result: GenerationResult
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """Main RAG pipeline orchestrator."""

    def __init__(
        self,
        retriever: Retriever,
        generator: LLMGenerator,
        config: Optional[RAGConfig] = None,
        prompt_template: Optional[str] = None,
        pre_retrieval_hook: Optional[Callable] = None,
        post_retrieval_hook: Optional[Callable] = None
    ):
        self.retriever = retriever
        self.generator = generator
        self.config = config or RAGConfig()
        self.pre_retrieval_hook = pre_retrieval_hook
        self.post_retrieval_hook = post_retrieval_hook

        self.prompt_template = prompt_template or """Use the following context to answer the question.
If you cannot answer based on the context, say so.

Context:
{context}

Question: {question}

Answer:"""

    def _format_context(self, documents: List[SearchResult]) -> str:
        """Format retrieved documents into context string."""
        if not documents:
            return "No relevant context found."

        # Deduplicate if configured
        if self.config.deduplicate_context:
            seen_content = set()
            unique_docs = []
            for doc in documents:
                content_hash = hash(doc.content[:200])  # Hash first 200 chars
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    unique_docs.append(doc)
            documents = unique_docs

        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(f"[{i}] Source: {source}\n{doc.content}")

        return "\n\n".join(context_parts)

    def _extract_sources(self, documents: List[SearchResult]) -> List[Dict[str, Any]]:
        """Extract source information from documents."""
        sources = []
        for doc in documents:
            sources.append({
                "id": doc.id,
                "content_preview": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                "score": doc.score,
                "metadata": doc.metadata
            })
        return sources

    def query(
        self,
        question: str,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> RAGResponse:
        """
        Execute a RAG query.

        Args:
            question: User question
            filter: Optional metadata filter for retrieval
            **kwargs: Additional arguments passed to generator

        Returns:
            RAGResponse with answer and sources
        """
        # Pre-retrieval hook
        if self.pre_retrieval_hook:
            question = self.pre_retrieval_hook(question)

        # Retrieve relevant documents
        retrieval_result = self.retriever.retrieve(
            query=question,
            k=self.config.retrieval_k,
            filter=filter
        )

        # Post-retrieval hook
        if self.post_retrieval_hook:
            retrieval_result = self.post_retrieval_hook(retrieval_result)

        # Filter by relevance threshold
        relevant_docs = [
            doc for doc in retrieval_result.documents
            if doc.score >= self.config.relevance_threshold
        ]

        # Format context
        context = self._format_context(relevant_docs)

        # Build prompt
        prompt = self.prompt_template.format(
            context=context,
            question=question
        )

        # Generate response
        generation_result = self.generator.generate(
            prompt=prompt,
            **kwargs
        )

        # Extract sources
        sources = self._extract_sources(relevant_docs) if self.config.include_sources else []

        return RAGResponse(
            answer=generation_result.content,
            sources=sources,
            retrieval_result=retrieval_result,
            generation_result=generation_result,
            metadata={
                "num_docs_retrieved": len(retrieval_result.documents),
                "num_docs_used": len(relevant_docs),
                "mode": self.config.mode.value
            }
        )

    def query_with_history(
        self,
        question: str,
        chat_history: List[Dict[str, str]],
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> RAGResponse:
        """
        Execute a RAG query with conversation history.

        Args:
            question: Current user question
            chat_history: List of {"role": "user/assistant", "content": "..."}
            filter: Optional metadata filter
            **kwargs: Additional arguments

        Returns:
            RAGResponse with answer and sources
        """
        # Reformulate question with history context
        if chat_history:
            history_context = "\n".join([
                f"{msg['role']}: {msg['content']}"
                for msg in chat_history[-4:]  # Last 4 messages
            ])
            contextualized_question = f"""Given the conversation history:
{history_context}

Current question: {question}

Reformulated standalone question:"""

            # Use generator to reformulate (simple approach)
            reformulation = self.generator.generate(contextualized_question)
            search_query = reformulation.content.strip()
        else:
            search_query = question

        # Use reformulated query for retrieval
        return self.query(search_query, filter=filter, **kwargs)

    def query_iterative(
        self,
        question: str,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> RAGResponse:
        """
        Iterative RAG with multiple retrieval rounds.

        Useful for complex questions that may need refinement.
        """
        accumulated_context = []
        current_query = question

        for iteration in range(self.config.max_iterations):
            # Retrieve
            retrieval_result = self.retriever.retrieve(
                query=current_query,
                k=self.config.retrieval_k,
                filter=filter
            )

            # Add new relevant docs
            for doc in retrieval_result.documents:
                if doc.score >= self.config.relevance_threshold:
                    if doc.id not in [d.id for d in accumulated_context]:
                        accumulated_context.append(doc)

            # Check if we have enough context
            if len(accumulated_context) >= self.config.retrieval_k:
                break

            # Generate follow-up query if needed
            if iteration < self.config.max_iterations - 1:
                context = self._format_context(accumulated_context)
                followup_prompt = f"""Based on the context so far, what additional information is needed to answer: {question}

Context so far:
{context}

Generate a search query to find missing information (or say "SUFFICIENT" if context is enough):"""

                followup = self.generator.generate(followup_prompt)
                if "SUFFICIENT" in followup.content.upper():
                    break
                current_query = followup.content.strip()

        # Final generation
        context = self._format_context(accumulated_context)
        prompt = self.prompt_template.format(context=context, question=question)
        generation_result = self.generator.generate(prompt, **kwargs)

        return RAGResponse(
            answer=generation_result.content,
            sources=self._extract_sources(accumulated_context),
            retrieval_result=retrieval_result,
            generation_result=generation_result,
            metadata={
                "iterations": iteration + 1,
                "total_docs": len(accumulated_context),
                "mode": "iterative"
            }
        )

    def stream(
        self,
        question: str,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Stream RAG response.

        Yields chunks of the generated response.
        """
        # Retrieve
        retrieval_result = self.retriever.retrieve(
            query=question,
            k=self.config.retrieval_k,
            filter=filter
        )

        # Filter by relevance
        relevant_docs = [
            doc for doc in retrieval_result.documents
            if doc.score >= self.config.relevance_threshold
        ]

        # Format context and prompt
        context = self._format_context(relevant_docs)
        prompt = self.prompt_template.format(context=context, question=question)

        # Stream generation
        for chunk in self.generator.generate_stream(prompt, **kwargs):
            yield chunk

        # Return sources at the end
        if self.config.include_sources:
            sources = self._extract_sources(relevant_docs)
            yield {"sources": sources}
