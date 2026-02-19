"""
Guardrail Module

Main guardrail orchestration for RAG systems.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
from enum import Enum

from .validators import Validator, ValidationResult, ValidationResponse


class GuardrailAction(Enum):
    """Actions to take when guardrail triggers."""
    BLOCK = "block"
    WARN = "warn"
    MODIFY = "modify"
    LOG = "log"
    PASS = "pass"


@dataclass
class GuardrailConfig:
    """Configuration for guardrail behavior."""
    input_validators: List[Validator] = field(default_factory=list)
    output_validators: List[Validator] = field(default_factory=list)
    on_input_fail: GuardrailAction = GuardrailAction.BLOCK
    on_output_fail: GuardrailAction = GuardrailAction.MODIFY
    on_warn: GuardrailAction = GuardrailAction.LOG
    log_callback: Optional[Callable] = None
    fallback_response: str = "I apologize, but I cannot process this request."


@dataclass
class GuardrailResult:
    """Result from guardrail check."""
    passed: bool
    action_taken: GuardrailAction
    original_content: str
    modified_content: Optional[str]
    validation_results: List[ValidationResponse]
    metadata: Dict[str, Any] = field(default_factory=dict)


class Guardrail:
    """
    Main guardrail class for protecting RAG systems.

    Provides:
    - Input validation before processing
    - Output validation before returning
    - Configurable actions on violations
    - Logging and monitoring
    """

    def __init__(self, config: Optional[GuardrailConfig] = None):
        self.config = config or GuardrailConfig()
        self._stats = {
            "input_checks": 0,
            "input_blocks": 0,
            "output_checks": 0,
            "output_blocks": 0,
            "warnings": 0
        }

    def _log(self, message: str, level: str = "info", details: Optional[Dict] = None):
        """Log guardrail events."""
        if self.config.log_callback:
            self.config.log_callback({
                "message": message,
                "level": level,
                "details": details
            })

    def check_input(
        self,
        content: str,
        context: Optional[Dict[str, Any]] = None
    ) -> GuardrailResult:
        """
        Check input against configured validators.

        Args:
            content: User input to validate
            context: Optional context for validation

        Returns:
            GuardrailResult with validation outcome
        """
        self._stats["input_checks"] += 1
        results = []
        modified_content = content
        failed = False
        warned = False

        for validator in self.config.input_validators:
            result = validator.validate(content, context)
            results.append(result)

            if result.result == ValidationResult.FAIL:
                failed = True
                self._log(
                    f"Input validation failed: {result.message}",
                    "warning",
                    result.details
                )

            elif result.result == ValidationResult.WARN:
                warned = True
                self._log(
                    f"Input validation warning: {result.message}",
                    "info",
                    result.details
                )

            if result.modified_content:
                modified_content = result.modified_content

        if failed:
            self._stats["input_blocks"] += 1
            action = self.config.on_input_fail

            if action == GuardrailAction.BLOCK:
                return GuardrailResult(
                    passed=False,
                    action_taken=action,
                    original_content=content,
                    modified_content=None,
                    validation_results=results
                )
            elif action == GuardrailAction.MODIFY:
                return GuardrailResult(
                    passed=True,
                    action_taken=action,
                    original_content=content,
                    modified_content=modified_content,
                    validation_results=results
                )

        if warned:
            self._stats["warnings"] += 1

        return GuardrailResult(
            passed=True,
            action_taken=GuardrailAction.PASS,
            original_content=content,
            modified_content=None,
            validation_results=results
        )

    def check_output(
        self,
        content: str,
        context: Optional[Dict[str, Any]] = None
    ) -> GuardrailResult:
        """
        Check output against configured validators.

        Args:
            content: LLM output to validate
            context: Optional context (e.g., source documents)

        Returns:
            GuardrailResult with validation outcome
        """
        self._stats["output_checks"] += 1
        results = []
        modified_content = content
        failed = False
        warned = False

        for validator in self.config.output_validators:
            result = validator.validate(modified_content, context)
            results.append(result)

            if result.result == ValidationResult.FAIL:
                failed = True
                self._log(
                    f"Output validation failed: {result.message}",
                    "warning",
                    result.details
                )
                if result.modified_content:
                    modified_content = result.modified_content

            elif result.result == ValidationResult.WARN:
                warned = True
                self._log(
                    f"Output validation warning: {result.message}",
                    "info",
                    result.details
                )
                if result.modified_content:
                    modified_content = result.modified_content

        if failed:
            self._stats["output_blocks"] += 1
            action = self.config.on_output_fail

            if action == GuardrailAction.BLOCK:
                return GuardrailResult(
                    passed=False,
                    action_taken=action,
                    original_content=content,
                    modified_content=self.config.fallback_response,
                    validation_results=results
                )
            elif action == GuardrailAction.MODIFY:
                return GuardrailResult(
                    passed=True,
                    action_taken=action,
                    original_content=content,
                    modified_content=modified_content,
                    validation_results=results
                )

        if warned:
            self._stats["warnings"] += 1

        return GuardrailResult(
            passed=True,
            action_taken=GuardrailAction.PASS,
            original_content=content,
            modified_content=modified_content if modified_content != content else None,
            validation_results=results
        )

    def wrap_pipeline(
        self,
        pipeline_func: Callable,
    ) -> Callable:
        """
        Wrap a RAG pipeline with guardrails.

        Args:
            pipeline_func: Function that takes query and returns response

        Returns:
            Wrapped function with guardrails
        """
        def wrapped(query: str, **kwargs) -> Dict[str, Any]:
            # Check input
            input_result = self.check_input(query)
            if not input_result.passed:
                return {
                    "response": self.config.fallback_response,
                    "guardrail_triggered": True,
                    "guardrail_result": input_result
                }

            # Use modified input if available
            processed_query = input_result.modified_content or query

            # Run pipeline
            pipeline_response = pipeline_func(processed_query, **kwargs)

            # Extract response content
            if isinstance(pipeline_response, str):
                response_content = pipeline_response
            elif hasattr(pipeline_response, "answer"):
                response_content = pipeline_response.answer
            elif isinstance(pipeline_response, dict):
                response_content = pipeline_response.get("response", str(pipeline_response))
            else:
                response_content = str(pipeline_response)

            # Check output
            output_result = self.check_output(
                response_content,
                context=kwargs.get("context", {})
            )

            final_response = output_result.modified_content or response_content

            return {
                "response": final_response,
                "original_response": response_content if output_result.modified_content else None,
                "guardrail_triggered": output_result.action_taken != GuardrailAction.PASS,
                "guardrail_result": output_result
            }

        return wrapped

    def get_stats(self) -> Dict[str, int]:
        """Get guardrail statistics."""
        return self._stats.copy()

    def reset_stats(self) -> None:
        """Reset statistics."""
        for key in self._stats:
            self._stats[key] = 0

    def add_input_validator(self, validator: Validator) -> None:
        """Add an input validator."""
        self.config.input_validators.append(validator)

    def add_output_validator(self, validator: Validator) -> None:
        """Add an output validator."""
        self.config.output_validators.append(validator)
