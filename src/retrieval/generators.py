"""
LLM Generators Module

Provides generators for RAG response generation.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Generator


@dataclass
class GenerationResult:
    """Result from generation."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    finish_reason: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class LLMGenerator(ABC):
    """Abstract base class for LLM generators."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> GenerationResult:
        """Generate a response."""
        pass

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming response."""
        pass


class OpenAIGenerator(LLMGenerator):
    """OpenAI GPT generator."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or (
            "You are a helpful assistant that answers questions based on the provided context. "
            "If the context doesn't contain relevant information, say so."
        )

        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

    def _build_messages(
        self,
        prompt: str,
        context: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Build message list for the API."""
        messages = [{"role": "system", "content": self.system_prompt}]

        if context:
            messages.append({
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {prompt}"
            })
        else:
            messages.append({"role": "user", "content": prompt})

        return messages

    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> GenerationResult:
        """Generate a response using OpenAI."""
        messages = self._build_messages(prompt, context)

        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens)
        )

        return GenerationResult(
            content=response.choices[0].message.content,
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=response.choices[0].finish_reason
        )

    def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming response."""
        messages = self._build_messages(prompt, context)

        stream = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class AnthropicGenerator(LLMGenerator):
    """Anthropic Claude generator."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ):
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or (
            "You are a helpful assistant that answers questions based on the provided context. "
            "If the context doesn't contain relevant information, say so."
        )

        if not self.api_key:
            raise ValueError("Anthropic API key is required")

        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("anthropic package required. Install with: pip install anthropic")

    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> GenerationResult:
        """Generate a response using Claude."""
        if context:
            user_message = f"Context:\n{context}\n\nQuestion: {prompt}"
        else:
            user_message = prompt

        response = self.client.messages.create(
            model=kwargs.get("model", self.model),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_message}]
        )

        return GenerationResult(
            content=response.content[0].text,
            model=response.model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            },
            finish_reason=response.stop_reason
        )

    def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate a streaming response."""
        if context:
            user_message = f"Context:\n{context}\n\nQuestion: {prompt}"
        else:
            user_message = prompt

        with self.client.messages.stream(
            model=kwargs.get("model", self.model),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_message}]
        ) as stream:
            for text in stream.text_stream:
                yield text


class LocalLLMGenerator(LLMGenerator):
    """Local LLM generator using Ollama or similar."""

    def __init__(
        self,
        model: str = "llama2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or (
            "You are a helpful assistant that answers questions based on the provided context."
        )

    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> GenerationResult:
        """Generate using local LLM."""
        import requests

        if context:
            full_prompt = f"{self.system_prompt}\n\nContext:\n{context}\n\nQuestion: {prompt}"
        else:
            full_prompt = f"{self.system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            }
        )
        response.raise_for_status()
        data = response.json()

        return GenerationResult(
            content=data["response"],
            model=self.model,
            metadata={"eval_count": data.get("eval_count")}
        )

    def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Generate streaming response from local LLM."""
        import requests

        if context:
            full_prompt = f"{self.system_prompt}\n\nContext:\n{context}\n\nQuestion: {prompt}"
        else:
            full_prompt = f"{self.system_prompt}\n\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            },
            stream=True
        )

        for line in response.iter_lines():
            if line:
                import json
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]
