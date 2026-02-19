"""
Prompt Optimizer Module

Automated prompt optimization and testing.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable
import random

from .template import PromptTemplate
from .manager import PromptManager


@dataclass
class OptimizationResult:
    """Result from prompt optimization."""
    best_prompt: PromptTemplate
    best_score: float
    all_results: List[Dict[str, Any]]
    iterations: int


class PromptOptimizer:
    """
    Optimize prompts through iterative testing.

    Strategies:
    - Grid search over prompt variations
    - A/B testing
    - LLM-based prompt rewriting
    """

    def __init__(
        self,
        evaluator: Callable,
        llm_generator: Optional[Any] = None
    ):
        self.evaluator = evaluator
        self.llm_generator = llm_generator

    def grid_search(
        self,
        base_template: str,
        variations: Dict[str, List[str]],
        test_cases: List[Dict[str, Any]],
        metric: str = "score"
    ) -> OptimizationResult:
        """
        Grid search over prompt variations.

        Args:
            base_template: Base template with placeholders
            variations: Dict of placeholder -> list of values to try
            test_cases: Test cases for evaluation
            metric: Metric to optimize

        Returns:
            OptimizationResult with best prompt
        """
        from itertools import product

        keys = list(variations.keys())
        value_lists = [variations[k] for k in keys]

        all_results = []
        best_score = float('-inf')
        best_prompt = None

        for values in product(*value_lists):
            variation_dict = dict(zip(keys, values))
            template_str = base_template
            for key, value in variation_dict.items():
                template_str = template_str.replace(f"{{{key}}}", value)

            prompt = PromptTemplate(template=template_str)

            scores = []
            for test_case in test_cases:
                result = self.evaluator(prompt, test_case)
                scores.append(result.get(metric, 0))

            avg_score = sum(scores) / len(scores)

            all_results.append({
                "variations": variation_dict,
                "score": avg_score,
                "prompt": template_str
            })

            if avg_score > best_score:
                best_score = avg_score
                best_prompt = prompt

        all_results.sort(key=lambda x: x["score"], reverse=True)

        return OptimizationResult(
            best_prompt=best_prompt,
            best_score=best_score,
            all_results=all_results,
            iterations=len(all_results)
        )

    def ab_test(
        self,
        prompts: List[PromptTemplate],
        test_cases: List[Dict[str, Any]],
        metric: str = "score",
        num_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        A/B test multiple prompts.

        Args:
            prompts: List of prompts to test
            test_cases: Test cases for evaluation
            metric: Metric to compare
            num_samples: Number of samples per prompt (default: all)

        Returns:
            Comparison results
        """
        results = {i: [] for i in range(len(prompts))}

        samples = test_cases
        if num_samples and num_samples < len(test_cases):
            samples = random.sample(test_cases, num_samples)

        for test_case in samples:
            for i, prompt in enumerate(prompts):
                result = self.evaluator(prompt, test_case)
                results[i].append(result.get(metric, 0))

        analysis = {}
        for i, scores in results.items():
            analysis[f"prompt_{i}"] = {
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
                "std": self._std(scores),
                "samples": len(scores)
            }

        best_idx = max(analysis.keys(), key=lambda k: analysis[k]["mean"])
        analysis["winner"] = best_idx
        analysis["prompts"] = [p.template for p in prompts]

        return analysis

    def _std(self, values: List[float]) -> float:
        """Calculate standard deviation."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5

    def llm_rewrite(
        self,
        prompt: PromptTemplate,
        feedback: str,
        num_variations: int = 3
    ) -> List[PromptTemplate]:
        """
        Use LLM to rewrite and improve a prompt.

        Args:
            prompt: Original prompt
            feedback: Feedback on what to improve
            num_variations: Number of variations to generate

        Returns:
            List of improved prompt variations
        """
        if not self.llm_generator:
            raise ValueError("LLM generator required for prompt rewriting")

        rewrite_prompt = f"""Improve the following prompt template based on the feedback.
Generate {num_variations} improved versions.

Original Prompt:
{prompt.template}

Feedback:
{feedback}

Generate {num_variations} improved versions. For each version, output ONLY the improved prompt text, separated by "---".
"""

        response = self.llm_generator.generate(rewrite_prompt)
        variations = response.content.split("---")

        return [
            PromptTemplate(
                template=v.strip(),
                name=f"{prompt.name}_v{i}" if prompt.name else None
            )
            for i, v in enumerate(variations)
            if v.strip()
        ]

    def iterative_optimization(
        self,
        initial_prompt: PromptTemplate,
        test_cases: List[Dict[str, Any]],
        metric: str = "score",
        max_iterations: int = 5,
        improvement_threshold: float = 0.01
    ) -> OptimizationResult:
        """
        Iteratively optimize a prompt using LLM rewriting.

        Args:
            initial_prompt: Starting prompt
            test_cases: Test cases for evaluation
            metric: Metric to optimize
            max_iterations: Maximum optimization iterations
            improvement_threshold: Minimum improvement to continue

        Returns:
            OptimizationResult with best prompt
        """
        if not self.llm_generator:
            raise ValueError("LLM generator required for iterative optimization")

        current_prompt = initial_prompt
        all_results = []

        current_scores = [
            self.evaluator(current_prompt, tc).get(metric, 0)
            for tc in test_cases
        ]
        current_score = sum(current_scores) / len(current_scores)

        all_results.append({
            "iteration": 0,
            "prompt": current_prompt.template,
            "score": current_score
        })

        for iteration in range(1, max_iterations + 1):
            feedback = f"""Current performance score: {current_score:.4f}
Please improve the prompt to achieve higher scores.
Focus on clarity, specificity, and instruction quality."""

            variations = self.llm_rewrite(current_prompt, feedback, num_variations=3)

            best_variation = None
            best_variation_score = current_score

            for var in variations:
                scores = [
                    self.evaluator(var, tc).get(metric, 0)
                    for tc in test_cases
                ]
                avg_score = sum(scores) / len(scores)

                if avg_score > best_variation_score:
                    best_variation_score = avg_score
                    best_variation = var

            if best_variation and (best_variation_score - current_score) > improvement_threshold:
                current_prompt = best_variation
                current_score = best_variation_score
                all_results.append({
                    "iteration": iteration,
                    "prompt": current_prompt.template,
                    "score": current_score
                })
            else:
                break

        return OptimizationResult(
            best_prompt=current_prompt,
            best_score=current_score,
            all_results=all_results,
            iterations=len(all_results)
        )
