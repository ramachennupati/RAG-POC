"""
Prompt Template Module

Provides templating for RAG prompts with variable substitution,
conditional sections, and formatting options.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class PromptRole(Enum):
    """Roles for chat prompts."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class PromptTemplate:
    """
    A prompt template with variable substitution.

    Supports:
    - Variable substitution: {variable_name}
    - Conditional sections: {?condition}...{/condition}
    - Default values: {variable_name:default_value}
    - Formatters: {variable_name|upper}, {variable_name|truncate:100}
    """

    template: str
    name: Optional[str] = None
    description: Optional[str] = None
    required_variables: List[str] = field(default_factory=list)
    default_values: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    FORMATTERS = {
        "upper": lambda x: str(x).upper(),
        "lower": lambda x: str(x).lower(),
        "title": lambda x: str(x).title(),
        "strip": lambda x: str(x).strip(),
        "truncate": lambda x, n: str(x)[:int(n)] + "..." if len(str(x)) > int(n) else str(x),
        "wordcount": lambda x: str(len(str(x).split())),
        "charcount": lambda x: str(len(str(x))),
        "newlines_to_spaces": lambda x: str(x).replace("\n", " "),
        "bullet_list": lambda x: "\n".join(f"- {item}" for item in x) if isinstance(x, list) else str(x),
        "numbered_list": lambda x: "\n".join(f"{i+1}. {item}" for i, item in enumerate(x)) if isinstance(x, list) else str(x),
    }

    def __post_init__(self):
        if not self.required_variables:
            self.required_variables = self._extract_variables()

    def _extract_variables(self) -> List[str]:
        """Extract variable names from template."""
        pattern = r'\{([a-zA-Z_][a-zA-Z0-9_]*)(?::[^}]*)?\}'
        matches = re.findall(pattern, self.template)
        return list(set(matches))

    def _apply_formatter(self, value: Any, formatter_str: str) -> str:
        """Apply a formatter to a value."""
        parts = formatter_str.split(":")
        formatter_name = parts[0]
        formatter_args = parts[1:] if len(parts) > 1 else []

        if formatter_name in self.FORMATTERS:
            formatter = self.FORMATTERS[formatter_name]
            if formatter_args:
                return formatter(value, *formatter_args)
            return formatter(value)

        return str(value)

    def _process_conditionals(self, text: str, variables: Dict[str, Any]) -> str:
        """Process conditional sections."""
        pattern = r'\{\?(\w+)\}(.*?)\{/\1\}'

        def replace_conditional(match):
            condition_var = match.group(1)
            content = match.group(2)
            value = variables.get(condition_var)
            if value:
                return content
            return ""

        return re.sub(pattern, replace_conditional, text, flags=re.DOTALL)

    def format(self, **kwargs) -> str:
        """Format the template with provided variables."""
        variables = {**self.default_values, **kwargs}

        missing = [v for v in self.required_variables if v not in variables]
        if missing:
            raise ValueError(f"Missing required variables: {missing}")

        result = self.template
        result = self._process_conditionals(result, variables)

        def replace_variable(match):
            full_match = match.group(0)
            var_name = match.group(1)
            formatter = match.group(3) if match.group(3) else None
            default = match.group(5) if match.group(5) else None

            value = variables.get(var_name)
            if value is None:
                if default is not None:
                    value = default
                else:
                    return full_match

            if formatter:
                value = self._apply_formatter(value, formatter)

            return str(value)

        pattern = r'\{([a-zA-Z_][a-zA-Z0-9_]*)(\|([a-zA-Z_]+(?::[^}]*)?))?(:((?:[^{}]|\{[^}]*\})*))?}'
        result = re.sub(pattern, replace_variable, result)

        return result

    def partial(self, **kwargs) -> "PromptTemplate":
        """Create a new template with some variables filled in."""
        new_defaults = {**self.default_values, **kwargs}
        return PromptTemplate(
            template=self.template,
            name=self.name,
            description=self.description,
            default_values=new_defaults,
            metadata=self.metadata
        )


@dataclass
class ChatMessage:
    """A single chat message."""
    role: PromptRole
    content: str
    name: Optional[str] = None


@dataclass
class ChatPromptTemplate:
    """Template for chat-based prompts with multiple messages."""

    messages: List[ChatMessage]
    name: Optional[str] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_messages(cls, messages: List[tuple], name: Optional[str] = None) -> "ChatPromptTemplate":
        """Create from list of (role, content) tuples."""
        chat_messages = []
        for role, content in messages:
            if isinstance(role, str):
                role = PromptRole(role)
            chat_messages.append(ChatMessage(role=role, content=content))
        return cls(messages=chat_messages, name=name)

    def format(self, **kwargs) -> List[Dict[str, str]]:
        """Format all messages with variables."""
        formatted = []
        for msg in self.messages:
            template = PromptTemplate(template=msg.content)
            formatted_content = template.format(**kwargs)
            formatted.append({
                "role": msg.role.value,
                "content": formatted_content
            })
        return formatted

    def format_for_openai(self, **kwargs) -> List[Dict[str, str]]:
        """Format messages for OpenAI API."""
        return self.format(**kwargs)

    def format_for_anthropic(self, **kwargs) -> tuple:
        """Format messages for Anthropic API."""
        formatted = self.format(**kwargs)
        system = None
        messages = []
        for msg in formatted:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                messages.append(msg)
        return system, messages


# Pre-built RAG prompt templates
RAG_TEMPLATES = {
    "simple": PromptTemplate(
        name="simple_rag",
        template="""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:""",
        description="Simple RAG prompt"
    ),

    "detailed": PromptTemplate(
        name="detailed_rag",
        template="""You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Only use information from the context to answer
- If the context doesn't contain relevant information, say so
- Cite sources when possible using [Source: X] format
- Be concise but thorough

Context:
{context}

Question: {question}

Answer:""",
        description="Detailed RAG prompt with citations"
    ),

    "conversational": PromptTemplate(
        name="conversational_rag",
        template="""You are a helpful conversational assistant. Use the context and conversation history to answer questions naturally.

Context:
{context}

{?conversation_history}
Previous Conversation:
{conversation_history}
{/conversation_history}

User: {question}
Assistant:""",
        description="Conversational RAG prompt"
    ),

    "step_by_step": PromptTemplate(
        name="step_by_step_rag",
        template="""Answer the question step by step using the provided context.

Context:
{context}

Question: {question}

Think through this step by step:
1. First, identify the relevant information in the context
2. Then, formulate your answer based on that information
3. Finally, provide a clear, concise answer

Answer:""",
        description="Step-by-step reasoning RAG prompt"
    ),
}

