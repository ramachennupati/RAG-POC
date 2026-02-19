"""
Validators Module

Input and output validation for RAG systems.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Pattern
from enum import Enum


class ValidationResult(Enum):
    """Validation result types."""
    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"


@dataclass
class ValidationResponse:
    """Response from a validator."""
    result: ValidationResult
    message: str
    details: Optional[Dict[str, Any]] = None
    modified_content: Optional[str] = None


class Validator(ABC):
    """Abstract base class for validators."""

    @abstractmethod
    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Validate content and return result."""
        pass

    def __call__(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        return self.validate(content, context)


class InputValidator(Validator):
    """Validates user input before processing."""

    def __init__(
        self,
        max_length: int = 10000,
        min_length: int = 1,
        blocked_patterns: Optional[List[str]] = None,
        required_patterns: Optional[List[str]] = None,
        allow_empty: bool = False
    ):
        self.max_length = max_length
        self.min_length = min_length
        self.blocked_patterns = [re.compile(p, re.IGNORECASE) for p in (blocked_patterns or [])]
        self.required_patterns = [re.compile(p, re.IGNORECASE) for p in (required_patterns or [])]
        self.allow_empty = allow_empty

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Validate input content."""
        # Check empty
        if not content.strip():
            if self.allow_empty:
                return ValidationResponse(ValidationResult.PASS, "Empty input allowed")
            return ValidationResponse(ValidationResult.FAIL, "Input cannot be empty")

        # Check length
        if len(content) > self.max_length:
            return ValidationResponse(
                ValidationResult.FAIL,
                f"Input too long: {len(content)} > {self.max_length}",
                details={"length": len(content), "max": self.max_length}
            )

        if len(content) < self.min_length:
            return ValidationResponse(
                ValidationResult.FAIL,
                f"Input too short: {len(content)} < {self.min_length}",
                details={"length": len(content), "min": self.min_length}
            )

        # Check blocked patterns
        for pattern in self.blocked_patterns:
            if pattern.search(content):
                return ValidationResponse(
                    ValidationResult.FAIL,
                    f"Input contains blocked content",
                    details={"pattern": pattern.pattern}
                )

        # Check required patterns
        for pattern in self.required_patterns:
            if not pattern.search(content):
                return ValidationResponse(
                    ValidationResult.FAIL,
                    f"Input missing required content",
                    details={"pattern": pattern.pattern}
                )

        return ValidationResponse(ValidationResult.PASS, "Input validation passed")


class OutputValidator(Validator):
    """Validates LLM output before returning to user."""

    def __init__(
        self,
        max_length: int = 50000,
        blocked_patterns: Optional[List[str]] = None,
        required_content: Optional[List[str]] = None,
        ensure_complete: bool = True
    ):
        self.max_length = max_length
        self.blocked_patterns = [re.compile(p, re.IGNORECASE) for p in (blocked_patterns or [])]
        self.required_content = required_content or []
        self.ensure_complete = ensure_complete

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Validate output content."""
        # Check length
        if len(content) > self.max_length:
            truncated = content[:self.max_length] + "..."
            return ValidationResponse(
                ValidationResult.WARN,
                "Output truncated due to length",
                details={"original_length": len(content)},
                modified_content=truncated
            )

        # Check blocked patterns
        for pattern in self.blocked_patterns:
            match = pattern.search(content)
            if match:
                return ValidationResponse(
                    ValidationResult.FAIL,
                    "Output contains blocked content",
                    details={"pattern": pattern.pattern, "match": match.group()}
                )

        # Check completeness (ends with proper punctuation)
        if self.ensure_complete:
            stripped = content.strip()
            if stripped and stripped[-1] not in '.!?"\'])}':
                return ValidationResponse(
                    ValidationResult.WARN,
                    "Output may be incomplete",
                    details={"last_char": stripped[-1] if stripped else None}
                )

        return ValidationResponse(ValidationResult.PASS, "Output validation passed")


class ContentFilter(Validator):
    """Filters content based on categories."""

    DEFAULT_CATEGORIES = {
        "profanity": [
            r'\b(damn|hell|crap)\b',  # Mild examples - real implementation would be more comprehensive
        ],
        "violence": [
            r'\b(kill|murder|attack|weapon)\b',
        ],
        "adult": [
            r'\b(explicit|adult|nsfw)\b',
        ],
    }

    def __init__(
        self,
        categories: Optional[Dict[str, List[str]]] = None,
        block_categories: Optional[List[str]] = None,
        warn_categories: Optional[List[str]] = None,
        replacement: str = "[FILTERED]"
    ):
        self.categories = categories or self.DEFAULT_CATEGORIES
        self.block_categories = set(block_categories or [])
        self.warn_categories = set(warn_categories or [])
        self.replacement = replacement

        # Compile patterns
        self.compiled_patterns: Dict[str, List[Pattern]] = {}
        for cat, patterns in self.categories.items():
            self.compiled_patterns[cat] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Filter content based on categories."""
        detected = {}
        modified = content

        for category, patterns in self.compiled_patterns.items():
            matches = []
            for pattern in patterns:
                for match in pattern.finditer(content):
                    matches.append(match.group())
                    if category in self.block_categories:
                        modified = pattern.sub(self.replacement, modified)

            if matches:
                detected[category] = matches

        if not detected:
            return ValidationResponse(ValidationResult.PASS, "No filtered content detected")

        # Check for blocked categories
        blocked = [cat for cat in detected if cat in self.block_categories]
        if blocked:
            return ValidationResponse(
                ValidationResult.FAIL,
                f"Content blocked: {', '.join(blocked)}",
                details={"detected": detected, "blocked": blocked},
                modified_content=modified if modified != content else None
            )

        # Check for warned categories
        warned = [cat for cat in detected if cat in self.warn_categories]
        if warned:
            return ValidationResponse(
                ValidationResult.WARN,
                f"Content warning: {', '.join(warned)}",
                details={"detected": detected, "warned": warned}
            )

        return ValidationResponse(
            ValidationResult.PASS,
            "Content passed filter",
            details={"detected": detected}
        )


class PIIDetector(Validator):
    """Detects and optionally redacts Personally Identifiable Information."""

    PII_PATTERNS = {
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "phone": r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b',
        "ssn": r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
        "credit_card": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        "ip_address": r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
        "date_of_birth": r'\b(?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-](?:19|20)\d{2}\b',
    }

    def __init__(
        self,
        detect_types: Optional[List[str]] = None,
        redact: bool = False,
        redaction_char: str = "*",
        custom_patterns: Optional[Dict[str, str]] = None
    ):
        self.detect_types = detect_types or list(self.PII_PATTERNS.keys())
        self.redact = redact
        self.redaction_char = redaction_char

        self.patterns: Dict[str, Pattern] = {}
        for pii_type in self.detect_types:
            if pii_type in self.PII_PATTERNS:
                self.patterns[pii_type] = re.compile(self.PII_PATTERNS[pii_type])

        if custom_patterns:
            for pii_type, pattern in custom_patterns.items():
                self.patterns[pii_type] = re.compile(pattern)

    def _redact_match(self, match: re.Match, keep_chars: int = 2) -> str:
        """Redact a match, keeping some characters visible."""
        text = match.group()
        if len(text) <= keep_chars * 2:
            return self.redaction_char * len(text)
        return text[:keep_chars] + self.redaction_char * (len(text) - keep_chars * 2) + text[-keep_chars:]

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Detect PII in content."""
        detected = {}
        modified = content

        for pii_type, pattern in self.patterns.items():
            matches = pattern.findall(content)
            if matches:
                detected[pii_type] = matches
                if self.redact:
                    modified = pattern.sub(lambda m: self._redact_match(m), modified)

        if not detected:
            return ValidationResponse(ValidationResult.PASS, "No PII detected")

        return ValidationResponse(
            ValidationResult.WARN,
            f"PII detected: {', '.join(detected.keys())}",
            details={"pii_types": list(detected.keys()), "count": sum(len(v) for v in detected.values())},
            modified_content=modified if self.redact else None
        )


class ToxicityFilter(Validator):
    """Filters toxic or harmful content."""

    TOXIC_PATTERNS = [
        r'\b(hate|racist|sexist)\b',
        r'\b(threat|threaten|threatening)\b',
        r'\b(harass|harassment|bullying)\b',
    ]

    def __init__(
        self,
        threshold: float = 0.5,
        use_ml_model: bool = False,
        patterns: Optional[List[str]] = None
    ):
        self.threshold = threshold
        self.use_ml_model = use_ml_model
        self.patterns = [re.compile(p, re.IGNORECASE) for p in (patterns or self.TOXIC_PATTERNS)]

        if use_ml_model:
            self._load_model()

    def _load_model(self):
        """Load toxicity detection model."""
        try:
            from transformers import pipeline
            self.classifier = pipeline("text-classification", model="unitary/toxic-bert")
        except ImportError:
            self.use_ml_model = False
            self.classifier = None

    def _pattern_based_score(self, content: str) -> float:
        """Calculate toxicity score based on patterns."""
        matches = 0
        for pattern in self.patterns:
            matches += len(pattern.findall(content))

        # Simple scoring: more matches = higher toxicity
        words = len(content.split())
        if words == 0:
            return 0.0
        return min(1.0, matches / (words * 0.1))

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Check content for toxicity."""
        if self.use_ml_model and self.classifier:
            try:
                result = self.classifier(content[:512])[0]
                score = result["score"] if result["label"] == "toxic" else 1 - result["score"]
            except Exception:
                score = self._pattern_based_score(content)
        else:
            score = self._pattern_based_score(content)

        if score >= self.threshold:
            return ValidationResponse(
                ValidationResult.FAIL,
                f"Content flagged as potentially toxic",
                details={"toxicity_score": score, "threshold": self.threshold}
            )

        if score >= self.threshold * 0.5:
            return ValidationResponse(
                ValidationResult.WARN,
                f"Content may contain concerning language",
                details={"toxicity_score": score, "threshold": self.threshold}
            )

        return ValidationResponse(
            ValidationResult.PASS,
            "Content passed toxicity check",
            details={"toxicity_score": score}
        )


class HallucinationDetector(Validator):
    """Detects potential hallucinations in LLM output."""

    def __init__(
        self,
        check_citations: bool = True,
        check_factual_consistency: bool = True,
        embedding_model: Optional[Any] = None
    ):
        self.check_citations = check_citations
        self.check_factual_consistency = check_factual_consistency
        self.embedding_model = embedding_model

    def validate(self, content: str, context: Optional[Dict[str, Any]] = None) -> ValidationResponse:
        """Check for potential hallucinations."""
        if not context or "source_documents" not in context:
            return ValidationResponse(
                ValidationResult.WARN,
                "Cannot verify hallucinations without source context"
            )

        source_text = " ".join(context["source_documents"])
        issues = []

        # Check citation accuracy
        if self.check_citations:
            citation_pattern = r'\[Source:\s*([^\]]+)\]|\[(\d+)\]'
            citations = re.findall(citation_pattern, content)
            if citations:
                # Verify citations exist in sources
                for citation in citations:
                    cited = citation[0] or citation[1]
                    if cited.lower() not in source_text.lower():
                        issues.append(f"Unverified citation: {cited}")

        # Check factual consistency using keyword overlap
        if self.check_factual_consistency:
            content_sentences = re.split(r'[.!?]+', content)
            for sentence in content_sentences:
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue

                # Simple keyword overlap check
                sentence_words = set(re.findall(r'\b\w+\b', sentence.lower()))
                source_words = set(re.findall(r'\b\w+\b', source_text.lower()))

                overlap = len(sentence_words & source_words) / len(sentence_words) if sentence_words else 0

                if overlap < 0.2 and len(sentence_words) > 5:
                    issues.append(f"Low source overlap: {sentence[:50]}...")

        if issues:
            return ValidationResponse(
                ValidationResult.WARN,
                "Potential hallucinations detected",
                details={"issues": issues[:5]}  # Limit to first 5 issues
            )

        return ValidationResponse(ValidationResult.PASS, "No hallucinations detected")
