"""
Evaluation Dataset Module

Structures for evaluation test cases and datasets.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import csv


@dataclass
class TestCase:
    """A single evaluation test case."""
    id: str
    question: str
    reference_answer: Optional[str] = None
    relevant_doc_ids: Optional[List[str]] = None
    metadata_filter: Optional[Dict[str, Any]] = None
    expected_sources: Optional[List[str]] = None
    difficulty: str = "medium"
    category: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationDataset:
    """Collection of test cases for evaluation."""
    name: str
    test_cases: List[TestCase]
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.test_cases)

    def __iter__(self):
        return iter(self.test_cases)

    def filter_by_category(self, category: str) -> "EvaluationDataset":
        """Filter test cases by category."""
        filtered = [tc for tc in self.test_cases if tc.category == category]
        return EvaluationDataset(
            name=f"{self.name}_{category}",
            test_cases=filtered,
            description=f"Filtered by category: {category}",
            metadata=self.metadata
        )

    def filter_by_difficulty(self, difficulty: str) -> "EvaluationDataset":
        """Filter test cases by difficulty."""
        filtered = [tc for tc in self.test_cases if tc.difficulty == difficulty]
        return EvaluationDataset(
            name=f"{self.name}_{difficulty}",
            test_cases=filtered,
            description=f"Filtered by difficulty: {difficulty}",
            metadata=self.metadata
        )

    def sample(self, n: int, seed: Optional[int] = None) -> "EvaluationDataset":
        """Random sample of test cases."""
        import random
        if seed:
            random.seed(seed)
        sampled = random.sample(self.test_cases, min(n, len(self.test_cases)))
        return EvaluationDataset(
            name=f"{self.name}_sample_{n}",
            test_cases=sampled,
            description=f"Random sample of {n} cases",
            metadata=self.metadata
        )

    @classmethod
    def from_json(cls, filepath: str) -> "EvaluationDataset":
        """Load dataset from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        test_cases = []
        for tc_data in data.get("test_cases", []):
            test_cases.append(TestCase(
                id=tc_data.get("id", str(len(test_cases))),
                question=tc_data["question"],
                reference_answer=tc_data.get("reference_answer"),
                relevant_doc_ids=tc_data.get("relevant_doc_ids"),
                metadata_filter=tc_data.get("metadata_filter"),
                expected_sources=tc_data.get("expected_sources"),
                difficulty=tc_data.get("difficulty", "medium"),
                category=tc_data.get("category"),
                metadata=tc_data.get("metadata", {})
            ))

        return cls(
            name=data.get("name", "unnamed"),
            test_cases=test_cases,
            description=data.get("description"),
            metadata=data.get("metadata", {})
        )

    @classmethod
    def from_csv(
        cls,
        filepath: str,
        question_col: str = "question",
        answer_col: str = "answer",
        id_col: Optional[str] = None
    ) -> "EvaluationDataset":
        """Load dataset from CSV file."""
        test_cases = []

        with open(filepath, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                test_cases.append(TestCase(
                    id=row.get(id_col, str(i)) if id_col else str(i),
                    question=row[question_col],
                    reference_answer=row.get(answer_col),
                    category=row.get("category"),
                    difficulty=row.get("difficulty", "medium")
                ))

        return cls(
            name=filepath.split("/")[-1].replace(".csv", ""),
            test_cases=test_cases,
            description=f"Loaded from {filepath}"
        )

    @classmethod
    def from_huggingface(
        cls,
        dataset_name: str,
        split: str = "test",
        question_field: str = "question",
        answer_field: str = "answer",
        max_samples: Optional[int] = None
    ) -> "EvaluationDataset":
        """Load dataset from HuggingFace datasets."""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("datasets package required. Install with: pip install datasets")

        hf_dataset = load_dataset(dataset_name, split=split)

        if max_samples:
            hf_dataset = hf_dataset.select(range(min(max_samples, len(hf_dataset))))

        test_cases = []
        for i, item in enumerate(hf_dataset):
            test_cases.append(TestCase(
                id=str(i),
                question=item[question_field],
                reference_answer=item.get(answer_field),
                metadata={"source": dataset_name}
            ))

        return cls(
            name=dataset_name,
            test_cases=test_cases,
            description=f"HuggingFace dataset: {dataset_name}",
            metadata={"source": "huggingface", "split": split}
        )

    def to_json(self, filepath: str) -> None:
        """Save dataset to JSON file."""
        data = {
            "name": self.name,
            "description": self.description,
            "metadata": self.metadata,
            "test_cases": [
                {
                    "id": tc.id,
                    "question": tc.question,
                    "reference_answer": tc.reference_answer,
                    "relevant_doc_ids": tc.relevant_doc_ids,
                    "metadata_filter": tc.metadata_filter,
                    "expected_sources": tc.expected_sources,
                    "difficulty": tc.difficulty,
                    "category": tc.category,
                    "metadata": tc.metadata
                }
                for tc in self.test_cases
            ]
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        categories = {}
        difficulties = {}

        for tc in self.test_cases:
            if tc.category:
                categories[tc.category] = categories.get(tc.category, 0) + 1
            difficulties[tc.difficulty] = difficulties.get(tc.difficulty, 0) + 1

        return {
            "total_cases": len(self.test_cases),
            "with_reference_answers": sum(1 for tc in self.test_cases if tc.reference_answer),
            "with_relevant_docs": sum(1 for tc in self.test_cases if tc.relevant_doc_ids),
            "categories": categories,
            "difficulties": difficulties,
            "avg_question_length": sum(len(tc.question) for tc in self.test_cases) / len(self.test_cases) if self.test_cases else 0
        }


class SyntheticDatasetGenerator:
    """Generate synthetic evaluation datasets."""

    def __init__(self, llm_generator: Any):
        self.llm_generator = llm_generator

    def generate_from_documents(
        self,
        documents: List[Dict[str, Any]],
        questions_per_doc: int = 3,
        include_answers: bool = True
    ) -> EvaluationDataset:
        """Generate QA pairs from documents."""
        test_cases = []

        for doc in documents:
            content = doc.get("content", "")
            doc_id = doc.get("id", str(len(test_cases)))

            prompt = f"""Based on the following document, generate {questions_per_doc} question-answer pairs.
The questions should be diverse and test different aspects of the document.

Document:
{content[:3000]}

Generate questions and answers in the following JSON format:
[
  {{"question": "...", "answer": "..."}},
  ...
]"""

            try:
                response = self.llm_generator.generate(prompt)
                import re
                json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
                if json_match:
                    qa_pairs = json.loads(json_match.group())
                    for i, qa in enumerate(qa_pairs):
                        test_cases.append(TestCase(
                            id=f"{doc_id}_{i}",
                            question=qa["question"],
                            reference_answer=qa["answer"] if include_answers else None,
                            relevant_doc_ids=[doc_id],
                            metadata={"source_doc": doc_id}
                        ))
            except Exception as e:
                continue

        return EvaluationDataset(
            name="synthetic_dataset",
            test_cases=test_cases,
            description="Synthetically generated QA pairs",
            metadata={"generator": "llm", "questions_per_doc": questions_per_doc}
        )
