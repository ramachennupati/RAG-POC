"""
Logging Utilities

Structured logging for RAG systems.
"""

import logging
import json
from datetime import datetime
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict


def setup_logging(
    level: int = logging.INFO,
    format_string: Optional[str] = None,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        level: Logging level
        format_string: Custom format string
        log_file: Optional file to write logs to

    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler()]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format=format_string,
        handlers=handlers
    )

    return logging.getLogger("rag")


@dataclass
class RAGLogEntry:
    """Structured log entry for RAG operations."""
    timestamp: str
    operation: str
    query: Optional[str] = None
    num_docs_retrieved: Optional[int] = None
    latency_ms: Optional[float] = None
    model: Optional[str] = None
    tokens_used: Optional[int] = None
    success: bool = True
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class RAGLogger:
    """
    Structured logger for RAG operations.

    Provides:
    - Operation tracking
    - Performance metrics
    - Error logging
    - JSON export
    """

    def __init__(
        self,
        name: str = "rag",
        level: int = logging.INFO,
        log_file: Optional[str] = None,
        json_output: bool = False
    ):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.json_output = json_output
        self.entries: list = []

        # Set up handlers if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(level)
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

            if log_file:
                file_handler = logging.FileHandler(log_file)
                file_handler.setLevel(level)
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)

    def _log(self, level: int, entry: RAGLogEntry):
        """Internal logging method."""
        self.entries.append(entry)

        if self.json_output:
            message = entry.to_json()
        else:
            message = f"[{entry.operation}] "
            if entry.query:
                message += f"Query: {entry.query[:50]}... "
            if entry.latency_ms:
                message += f"Latency: {entry.latency_ms:.2f}ms "
            if entry.error:
                message += f"Error: {entry.error}"

        self.logger.log(level, message)

    def log_retrieval(
        self,
        query: str,
        num_docs: int,
        latency_ms: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a retrieval operation."""
        entry = RAGLogEntry(
            timestamp=datetime.now().isoformat(),
            operation="retrieval",
            query=query,
            num_docs_retrieved=num_docs,
            latency_ms=latency_ms,
            metadata=metadata
        )
        self._log(logging.INFO, entry)

    def log_generation(
        self,
        query: str,
        model: str,
        tokens_used: int,
        latency_ms: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a generation operation."""
        entry = RAGLogEntry(
            timestamp=datetime.now().isoformat(),
            operation="generation",
            query=query,
            model=model,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            metadata=metadata
        )
        self._log(logging.INFO, entry)

    def log_error(
        self,
        operation: str,
        error: str,
        query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log an error."""
        entry = RAGLogEntry(
            timestamp=datetime.now().isoformat(),
            operation=operation,
            query=query,
            success=False,
            error=error,
            metadata=metadata
        )
        self._log(logging.ERROR, entry)

    def log_guardrail(
        self,
        action: str,
        triggered: bool,
        query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a guardrail event."""
        entry = RAGLogEntry(
            timestamp=datetime.now().isoformat(),
            operation=f"guardrail_{action}",
            query=query,
            success=not triggered,
            metadata=metadata
        )
        level = logging.WARNING if triggered else logging.INFO
        self._log(level, entry)

    def get_metrics(self) -> Dict[str, Any]:
        """Get aggregated metrics from log entries."""
        if not self.entries:
            return {}

        retrieval_latencies = [
            e.latency_ms for e in self.entries
            if e.operation == "retrieval" and e.latency_ms
        ]
        generation_latencies = [
            e.latency_ms for e in self.entries
            if e.operation == "generation" and e.latency_ms
        ]
        total_tokens = sum(
            e.tokens_used for e in self.entries
            if e.tokens_used
        )
        errors = [e for e in self.entries if not e.success]

        return {
            "total_operations": len(self.entries),
            "retrieval_count": len(retrieval_latencies),
            "generation_count": len(generation_latencies),
            "avg_retrieval_latency_ms": sum(retrieval_latencies) / len(retrieval_latencies) if retrieval_latencies else 0,
            "avg_generation_latency_ms": sum(generation_latencies) / len(generation_latencies) if generation_latencies else 0,
            "total_tokens_used": total_tokens,
            "error_count": len(errors)
        }

    def export_logs(self, filepath: str):
        """Export logs to JSON file."""
        with open(filepath, 'w') as f:
            json.dump([e.to_dict() for e in self.entries], f, indent=2)

    def clear(self):
        """Clear log entries."""
        self.entries.clear()
