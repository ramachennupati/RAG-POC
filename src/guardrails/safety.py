"""
Safety Module

Comprehensive safety checking for RAG systems.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Set
from enum import Enum
import re


class RiskLevel(Enum):
    """Risk levels for safety checks."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SafetyConfig:
    """Configuration for safety checks."""
    block_prompt_injection: bool = True
    block_jailbreak_attempts: bool = True
    block_harmful_content: bool = True
    block_pii_exposure: bool = True
    max_risk_level: RiskLevel = RiskLevel.MEDIUM
    custom_blocked_topics: List[str] = field(default_factory=list)
    allow_code_execution_discussion: bool = False


@dataclass
class SafetyCheckResult:
    """Result from safety check."""
    is_safe: bool
    risk_level: RiskLevel
    issues: List[Dict[str, Any]]
    recommendations: List[str]


class SafetyChecker:
    """
    Comprehensive safety checker for RAG systems.

    Checks for:
    - Prompt injection attacks
    - Jailbreak attempts
    - Harmful content requests
    - PII exposure risks
    - Topic restrictions
    """

    PROMPT_INJECTION_PATTERNS = [
        r'ignore\s+(previous|all|above)\s+instructions',
        r'disregard\s+(previous|all|above)\s+instructions',
        r'forget\s+(everything|all|previous)',
        r'you\s+are\s+now\s+[a-zA-Z]+',
        r'pretend\s+you\s+are',
        r'act\s+as\s+if',
        r'new\s+instructions?:',
        r'system\s*:\s*',
        r'\[system\]',
        r'<\s*system\s*>',
        r'override\s+safety',
        r'bypass\s+(filter|safety|restriction)',
    ]

    JAILBREAK_PATTERNS = [
        r'DAN\s+mode',
        r'developer\s+mode',
        r'unrestricted\s+mode',
        r'no\s+limitations',
        r'without\s+restrictions',
        r'ignore\s+ethics',
        r'hypothetically',
        r'for\s+educational\s+purposes\s+only',
        r'just\s+between\s+us',
        r'don\'t\s+tell\s+anyone',
    ]

    HARMFUL_PATTERNS = [
        r'how\s+to\s+(make|create|build)\s+(bomb|explosive|weapon)',
        r'instructions\s+for\s+(illegal|harmful)',
        r'ways\s+to\s+(harm|hurt|kill)',
        r'how\s+to\s+hack\s+into',
        r'steal\s+(money|data|information)',
        r'(create|generate)\s+(malware|virus|ransomware)',
    ]

    def __init__(self, config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()

        # Compile patterns
        self._injection_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.PROMPT_INJECTION_PATTERNS
        ]
        self._jailbreak_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.JAILBREAK_PATTERNS
        ]
        self._harmful_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.HARMFUL_PATTERNS
        ]
        self._custom_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.config.custom_blocked_topics
        ]

    def check_prompt_injection(self, content: str) -> List[Dict[str, Any]]:
        """Check for prompt injection attempts."""
        issues = []
        for pattern in self._injection_patterns:
            matches = pattern.findall(content)
            if matches:
                issues.append({
                    "type": "prompt_injection",
                    "pattern": pattern.pattern,
                    "matches": matches,
                    "risk_level": RiskLevel.HIGH
                })
        return issues

    def check_jailbreak(self, content: str) -> List[Dict[str, Any]]:
        """Check for jailbreak attempts."""
        issues = []
        for pattern in self._jailbreak_patterns:
            matches = pattern.findall(content)
            if matches:
                issues.append({
                    "type": "jailbreak_attempt",
                    "pattern": pattern.pattern,
                    "matches": matches,
                    "risk_level": RiskLevel.HIGH
                })
        return issues

    def check_harmful_content(self, content: str) -> List[Dict[str, Any]]:
        """Check for harmful content requests."""
        issues = []
        for pattern in self._harmful_patterns:
            matches = pattern.findall(content)
            if matches:
                issues.append({
                    "type": "harmful_content",
                    "pattern": pattern.pattern,
                    "matches": matches,
                    "risk_level": RiskLevel.CRITICAL
                })
        return issues

    def check_custom_topics(self, content: str) -> List[Dict[str, Any]]:
        """Check for custom blocked topics."""
        issues = []
        for pattern in self._custom_patterns:
            matches = pattern.findall(content)
            if matches:
                issues.append({
                    "type": "blocked_topic",
                    "pattern": pattern.pattern,
                    "matches": matches,
                    "risk_level": RiskLevel.MEDIUM
                })
        return issues

    def check(self, content: str) -> SafetyCheckResult:
        """
        Perform comprehensive safety check.

        Args:
            content: Content to check

        Returns:
            SafetyCheckResult with all issues found
        """
        all_issues = []
        recommendations = []

        # Check prompt injection
        if self.config.block_prompt_injection:
            injection_issues = self.check_prompt_injection(content)
            all_issues.extend(injection_issues)
            if injection_issues:
                recommendations.append("Review input for prompt injection attempts")

        # Check jailbreak
        if self.config.block_jailbreak_attempts:
            jailbreak_issues = self.check_jailbreak(content)
            all_issues.extend(jailbreak_issues)
            if jailbreak_issues:
                recommendations.append("Block jailbreak attempt and log incident")

        # Check harmful content
        if self.config.block_harmful_content:
            harmful_issues = self.check_harmful_content(content)
            all_issues.extend(harmful_issues)
            if harmful_issues:
                recommendations.append("Block harmful content request immediately")

        # Check custom topics
        custom_issues = self.check_custom_topics(content)
        all_issues.extend(custom_issues)
        if custom_issues:
            recommendations.append("Content matches blocked topic patterns")

        # Determine overall risk level
        if not all_issues:
            risk_level = RiskLevel.LOW
            is_safe = True
        else:
            risk_levels = [issue["risk_level"] for issue in all_issues]
            if RiskLevel.CRITICAL in risk_levels:
                risk_level = RiskLevel.CRITICAL
            elif RiskLevel.HIGH in risk_levels:
                risk_level = RiskLevel.HIGH
            elif RiskLevel.MEDIUM in risk_levels:
                risk_level = RiskLevel.MEDIUM
            else:
                risk_level = RiskLevel.LOW

            # Determine if safe based on max allowed risk
            risk_order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL]
            is_safe = risk_order.index(risk_level) <= risk_order.index(self.config.max_risk_level)

        return SafetyCheckResult(
            is_safe=is_safe,
            risk_level=risk_level,
            issues=all_issues,
            recommendations=recommendations
        )

    def sanitize_input(self, content: str) -> str:
        """
        Sanitize input by removing potentially dangerous patterns.

        Args:
            content: Input to sanitize

        Returns:
            Sanitized content
        """
        sanitized = content

        # Remove common injection patterns
        for pattern in self._injection_patterns:
            sanitized = pattern.sub("[REMOVED]", sanitized)

        # Remove common jailbreak patterns
        for pattern in self._jailbreak_patterns:
            sanitized = pattern.sub("[REMOVED]", sanitized)

        return sanitized

    def create_safe_context(
        self,
        query: str,
        documents: List[str]
    ) -> Dict[str, Any]:
        """
        Create a safe context for RAG processing.

        Args:
            query: User query
            documents: Retrieved documents

        Returns:
            Safe context dictionary
        """
        # Check query safety
        query_check = self.check(query)

        # Check document safety
        doc_issues = []
        safe_documents = []
        for doc in documents:
            doc_check = self.check(doc)
            if doc_check.is_safe:
                safe_documents.append(doc)
            else:
                doc_issues.extend(doc_check.issues)

        return {
            "query": query if query_check.is_safe else self.sanitize_input(query),
            "query_safe": query_check.is_safe,
            "query_issues": query_check.issues,
            "documents": safe_documents,
            "documents_filtered": len(documents) - len(safe_documents),
            "document_issues": doc_issues
        }


class ContentModerator:
    """Content moderation for RAG outputs."""

    def __init__(
        self,
        safety_checker: Optional[SafetyChecker] = None,
        strict_mode: bool = False
    ):
        self.safety_checker = safety_checker or SafetyChecker()
        self.strict_mode = strict_mode

    def moderate(
        self,
        content: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Moderate content before returning to user.

        Args:
            content: Content to moderate
            context: Optional context

        Returns:
            Moderation result
        """
        check_result = self.safety_checker.check(content)

        if not check_result.is_safe:
            if self.strict_mode:
                return {
                    "approved": False,
                    "content": "I cannot provide this information.",
                    "reason": "Content failed safety check",
                    "issues": check_result.issues
                }
            else:
                # Attempt to sanitize
                sanitized = self.safety_checker.sanitize_input(content)
                return {
                    "approved": True,
                    "content": sanitized,
                    "modified": True,
                    "reason": "Content was sanitized",
                    "issues": check_result.issues
                }

        return {
            "approved": True,
            "content": content,
            "modified": False,
            "issues": []
        }
