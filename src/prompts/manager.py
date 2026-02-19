"""
Prompt Manager Module

Manages prompt templates with versioning, storage, and retrieval.
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path

from .template import PromptTemplate


@dataclass
class PromptVersion:
    """A versioned prompt template."""
    version: str
    template: PromptTemplate
    created_at: str
    description: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    is_active: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class PromptManager:
    """
    Manages prompt templates with versioning and persistence.

    Features:
    - Version control for prompts
    - A/B testing support
    - Performance tracking
    - Template storage and retrieval
    """

    def __init__(self, storage_path: Optional[str] = None):
        self.storage_path = storage_path
        self.prompts: Dict[str, Dict[str, PromptVersion]] = {}

        if storage_path and os.path.exists(storage_path):
            self.load()

    def register(
        self,
        name: str,
        template: PromptTemplate,
        version: Optional[str] = None,
        description: Optional[str] = None,
        set_active: bool = True
    ) -> PromptVersion:
        """Register a new prompt template."""
        if name not in self.prompts:
            self.prompts[name] = {}

        if version is None:
            existing_versions = list(self.prompts[name].keys())
            if existing_versions:
                max_version = max(int(v.split(".")[0]) for v in existing_versions)
                version = f"{max_version + 1}.0"
            else:
                version = "1.0"

        prompt_version = PromptVersion(
            version=version,
            template=template,
            created_at=datetime.now().isoformat(),
            description=description,
            is_active=set_active
        )

        if set_active:
            for v in self.prompts[name].values():
                v.is_active = False

        self.prompts[name][version] = prompt_version

        if self.storage_path:
            self.save()

        return prompt_version

    def get(
        self,
        name: str,
        version: Optional[str] = None
    ) -> Optional[PromptTemplate]:
        """Get a prompt template by name and optionally version."""
        if name not in self.prompts:
            return None

        if version:
            prompt_version = self.prompts[name].get(version)
            return prompt_version.template if prompt_version else None

        for v in self.prompts[name].values():
            if v.is_active:
                return v.template

        versions = list(self.prompts[name].values())
        return versions[-1].template if versions else None

    def get_version(self, name: str, version: str) -> Optional[PromptVersion]:
        """Get a specific prompt version."""
        if name not in self.prompts:
            return None
        return self.prompts[name].get(version)

    def get_active(self, name: str) -> Optional[PromptVersion]:
        """Get the active version of a prompt."""
        if name not in self.prompts:
            return None

        for v in self.prompts[name].values():
            if v.is_active:
                return v
        return None

    def set_active(self, name: str, version: str) -> bool:
        """Set a specific version as active."""
        if name not in self.prompts or version not in self.prompts[name]:
            return False

        for v in self.prompts[name].values():
            v.is_active = False

        self.prompts[name][version].is_active = True

        if self.storage_path:
            self.save()

        return True

    def list_prompts(self) -> List[str]:
        """List all registered prompt names."""
        return list(self.prompts.keys())

    def list_versions(self, name: str) -> List[str]:
        """List all versions of a prompt."""
        if name not in self.prompts:
            return []
        return list(self.prompts[name].keys())

    def update_metrics(
        self,
        name: str,
        version: str,
        metrics: Dict[str, float]
    ) -> bool:
        """Update performance metrics for a prompt version."""
        prompt_version = self.get_version(name, version)
        if not prompt_version:
            return False

        prompt_version.metrics.update(metrics)

        if self.storage_path:
            self.save()

        return True

    def compare_versions(
        self,
        name: str,
        version1: str,
        version2: str
    ) -> Dict[str, Any]:
        """Compare metrics between two versions."""
        v1 = self.get_version(name, version1)
        v2 = self.get_version(name, version2)

        if not v1 or not v2:
            return {}

        comparison = {
            "version1": version1,
            "version2": version2,
            "metrics_comparison": {}
        }

        all_metrics = set(v1.metrics.keys()) | set(v2.metrics.keys())
        for metric in all_metrics:
            m1 = v1.metrics.get(metric, 0)
            m2 = v2.metrics.get(metric, 0)
            comparison["metrics_comparison"][metric] = {
                "v1": m1,
                "v2": m2,
                "diff": m2 - m1,
                "pct_change": ((m2 - m1) / m1 * 100) if m1 != 0 else 0
            }

        return comparison

    def delete(self, name: str, version: Optional[str] = None) -> bool:
        """Delete a prompt or specific version."""
        if name not in self.prompts:
            return False

        if version:
            if version in self.prompts[name]:
                del self.prompts[name][version]
                if not self.prompts[name]:
                    del self.prompts[name]
            else:
                return False
        else:
            del self.prompts[name]

        if self.storage_path:
            self.save()

        return True

    def save(self) -> None:
        """Save prompts to storage."""
        if not self.storage_path:
            return

        Path(self.storage_path).parent.mkdir(parents=True, exist_ok=True)

        data = {}
        for name, versions in self.prompts.items():
            data[name] = {}
            for version, prompt_version in versions.items():
                data[name][version] = {
                    "version": prompt_version.version,
                    "template": prompt_version.template.template,
                    "template_name": prompt_version.template.name,
                    "template_description": prompt_version.template.description,
                    "created_at": prompt_version.created_at,
                    "description": prompt_version.description,
                    "metrics": prompt_version.metrics,
                    "is_active": prompt_version.is_active,
                    "metadata": prompt_version.metadata
                }

        with open(self.storage_path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self) -> None:
        """Load prompts from storage."""
        if not self.storage_path or not os.path.exists(self.storage_path):
            return

        with open(self.storage_path, "r") as f:
            data = json.load(f)

        for name, versions in data.items():
            self.prompts[name] = {}
            for version, version_data in versions.items():
                template = PromptTemplate(
                    template=version_data["template"],
                    name=version_data.get("template_name"),
                    description=version_data.get("template_description")
                )
                self.prompts[name][version] = PromptVersion(
                    version=version_data["version"],
                    template=template,
                    created_at=version_data["created_at"],
                    description=version_data.get("description"),
                    metrics=version_data.get("metrics", {}),
                    is_active=version_data.get("is_active", False),
                    metadata=version_data.get("metadata", {})
                )

    def export(self, name: str) -> Dict[str, Any]:
        """Export all versions of a prompt."""
        if name not in self.prompts:
            return {}

        return {
            version: {
                "template": pv.template.template,
                "description": pv.description,
                "metrics": pv.metrics,
                "is_active": pv.is_active
            }
            for version, pv in self.prompts[name].items()
        }

    def import_prompt(
        self,
        name: str,
        data: Dict[str, Any],
        overwrite: bool = False
    ) -> bool:
        """Import prompt versions from exported data."""
        if name in self.prompts and not overwrite:
            return False

        self.prompts[name] = {}

        for version, version_data in data.items():
            template = PromptTemplate(
                template=version_data["template"],
                name=name,
                description=version_data.get("description")
            )
            self.prompts[name][version] = PromptVersion(
                version=version,
                template=template,
                created_at=datetime.now().isoformat(),
                description=version_data.get("description"),
                metrics=version_data.get("metrics", {}),
                is_active=version_data.get("is_active", False)
            )

        if self.storage_path:
            self.save()

        return True
