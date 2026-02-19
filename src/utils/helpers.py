"""
Utility Helpers

Common utility functions for the RAG system.
"""

import time
import functools
from typing import List, Any, TypeVar, Callable, Optional
from contextlib import contextmanager

T = TypeVar('T')


def chunk_list(lst: List[T], chunk_size: int) -> List[List[T]]:
    """Split a list into chunks of specified size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    Decorator for retrying functions with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries
        max_delay: Maximum delay between retries
        exponential_base: Base for exponential backoff
        exceptions: Tuple of exceptions to catch

    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(
                            base_delay * (exponential_base ** attempt),
                            max_delay
                        )
                        time.sleep(delay)

            raise last_exception

        return wrapper
    return decorator


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = "Timer"):
        self.name = name
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed: Optional[float] = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time

    @property
    def elapsed_ms(self) -> float:
        """Return elapsed time in milliseconds."""
        return (self.elapsed or 0) * 1000


@contextmanager
def timer(name: str = "Operation"):
    """Context manager that prints timing information."""
    t = Timer(name)
    with t:
        yield t
    print(f"{name} took {t.elapsed_ms:.2f}ms")


def get_token_count(text: str, model: str = "gpt-4") -> int:
    """
    Get approximate token count for text.

    Args:
        text: Text to count tokens for
        model: Model name for tokenizer

    Returns:
        Approximate token count
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except ImportError:
        # Fallback: rough estimate of ~4 chars per token
        return len(text) // 4


def truncate_text(
    text: str,
    max_tokens: int,
    model: str = "gpt-4",
    suffix: str = "..."
) -> str:
    """
    Truncate text to fit within token limit.

    Args:
        text: Text to truncate
        max_tokens: Maximum number of tokens
        model: Model name for tokenizer
        suffix: Suffix to add if truncated

    Returns:
        Truncated text
    """
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model)
        tokens = encoding.encode(text)

        if len(tokens) <= max_tokens:
            return text

        truncated_tokens = tokens[:max_tokens]
        truncated_text = encoding.decode(truncated_tokens)
        return truncated_text + suffix

    except ImportError:
        # Fallback: character-based truncation
        char_limit = max_tokens * 4
        if len(text) <= char_limit:
            return text
        return text[:char_limit] + suffix


def hash_text(text: str) -> str:
    """Generate a short hash for text."""
    import hashlib
    return hashlib.md5(text.encode()).hexdigest()[:12]


def flatten_dict(d: dict, parent_key: str = '', sep: str = '.') -> dict:
    """Flatten a nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def batch_process(
    items: List[T],
    process_fn: Callable[[List[T]], List[Any]],
    batch_size: int = 100,
    show_progress: bool = False
) -> List[Any]:
    """
    Process items in batches.

    Args:
        items: Items to process
        process_fn: Function to process a batch
        batch_size: Size of each batch
        show_progress: Whether to show progress bar

    Returns:
        Combined results from all batches
    """
    results = []
    batches = chunk_list(items, batch_size)

    if show_progress:
        try:
            from tqdm import tqdm
            batches = tqdm(batches, desc="Processing batches")
        except ImportError:
            pass

    for batch in batches:
        batch_results = process_fn(batch)
        results.extend(batch_results)

    return results
