"""
config/loader.py
----------------
Loads all YAML configuration files and applies environment variable overrides.
Environment variable format: LPCAF_<SECTION>_<KEY>  (uppercase, underscored)

Usage:
    from lpcaf.config.loader import AppConfig
    cfg = AppConfig()
    print(cfg.dimensions)
    print(cfg.models.examiner.model)
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _load_yaml(filename: str) -> Dict[str, Any]:
    path = CONFIG_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read an env var with the LPCAF_ prefix."""
    return os.environ.get(f"LPCAF_{key.upper()}", default)


# ---------------------------------------------------------------------------
# Dimension models
# ---------------------------------------------------------------------------

@dataclass
class DimensionConfig:
    id: str
    name: str
    label: str
    description: str
    trend_a_weight: float
    trend_b_weight: float


@dataclass
class CategoryConfig:
    key: str               # e.g. "cognitive"
    code: str              # single letter, e.g. "C"
    trend_a_label: str
    trend_b_label: str
    description: str
    dimensions: List[DimensionConfig] = field(default_factory=list)


@dataclass
class ScoringConfig:
    easy_count: int
    easy_points: int
    medium_count: int
    medium_points: int
    hard_count: int
    hard_points: int
    max_score_per_dimension: int
    max_score_total: int


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------

@dataclass
class ModelEndpointConfig:
    model: str
    base_url: str
    api_key_env: str
    max_tokens: int
    temperature: float
    timeout_seconds: int

    @property
    def api_key(self) -> Optional[str]:
        return os.environ.get(self.api_key_env)


@dataclass
class RuntimeConfig:
    output_dir: str
    log_level: str
    cache_questions: bool
    cache_dir: str
    retry_attempts: int
    retry_delay_seconds: int
    concurrent_requests: int


@dataclass
class ModelsConfig:
    examiner: ModelEndpointConfig
    target: ModelEndpointConfig
    judge: ModelEndpointConfig
    runtime: RuntimeConfig


# ---------------------------------------------------------------------------
# Career profile
# ---------------------------------------------------------------------------

@dataclass
class CareerEntry:
    title: str
    fit_score: float
    rationale: str = ""


@dataclass
class CareerProfile:
    type_code: str
    label: str
    summary: str
    careers: List[CareerEntry] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main config container
# ---------------------------------------------------------------------------

class AppConfig:
    """
    Central configuration object. Parses all YAML files and applies
    environment variable overrides on initialization.
    """

    def __init__(self) -> None:
        self._raw_dimensions = _load_yaml("dimensions.yaml")
        self._raw_models = _load_yaml("models.yaml")
        self._raw_careers = _load_yaml("careers.yaml")

        self.categories: List[CategoryConfig] = self._parse_categories()
        self.scoring: ScoringConfig = self._parse_scoring()
        self.models: ModelsConfig = self._parse_models()
        self.careers: Dict[str, CareerProfile] = self._parse_careers()

        logger.info(
            "Config loaded: %d categories, %d dimensions, %d career profiles",
            len(self.categories),
            sum(len(c.dimensions) for c in self.categories),
            len(self.careers),
        )

    # -----------------------------------------------------------------------
    # Parsers
    # -----------------------------------------------------------------------

    def _parse_categories(self) -> List[CategoryConfig]:
        cats = []
        for key, raw in self._raw_dimensions.get("categories", {}).items():
            dims = [
                DimensionConfig(
                    id=d["id"],
                    name=d["name"],
                    label=d["label"],
                    description=d["description"],
                    trend_a_weight=d["trend_a_weight"],
                    trend_b_weight=d["trend_b_weight"],
                )
                for d in raw.get("dimensions", [])
            ]
            cats.append(
                CategoryConfig(
                    key=key,
                    code=raw["code"],
                    trend_a_label=raw["trend_a_label"],
                    trend_b_label=raw["trend_b_label"],
                    description=raw["description"],
                    dimensions=dims,
                )
            )
        return cats

    def _parse_scoring(self) -> ScoringConfig:
        s = self._raw_dimensions.get("scoring", {})
        d = s.get("difficulties", {})
        return ScoringConfig(
            easy_count=d["easy"]["count"],
            easy_points=d["easy"]["points_each"],
            medium_count=d["medium"]["count"],
            medium_points=d["medium"]["points_each"],
            hard_count=d["hard"]["count"],
            hard_points=d["hard"]["points_each"],
            max_score_per_dimension=s["max_score_per_dimension"],
            max_score_total=s["max_score_total"],
        )

    def _parse_endpoint(self, section: str, raw: Dict[str, Any]) -> ModelEndpointConfig:
        model = _env(f"{section}_model") or raw["model"]
        base_url = _env(f"{section}_base_url") or raw["base_url"]

        # Validate that model and base_url are not placeholder strings
        if not model or model.startswith("LPCAF_") or model == "BASE_URL":
            raise ValueError(
                f"Invalid model config for '{section}': model must be set via "
                f"environment variable LPCAF_{section.upper()}_MODEL or in models.yaml"
            )

        if not base_url or base_url == "BASE_URL" or not base_url.startswith("http"):
            raise ValueError(
                f"Invalid base_url config for '{section}': base_url must be set via "
                f"environment variable LPCAF_{section.upper()}_BASE_URL or in models.yaml. "
                f"Expected format: https://api.example.com/v1"
            )

        return ModelEndpointConfig(
            model=model,
            base_url=base_url,
            api_key_env=raw["api_key_env"],
            max_tokens=int(_env(f"{section}_max_tokens") or raw["max_tokens"]),
            temperature=float(_env(f"{section}_temperature") or raw["temperature"]),
            timeout_seconds=int(
                _env(f"{section}_timeout") or raw["timeout_seconds"]
            ),
        )

    def _parse_models(self) -> ModelsConfig:
        raw = self._raw_models
        rt = raw.get("runtime", {})
        return ModelsConfig(
            examiner=self._parse_endpoint("examiner", raw["examiner"]),
            target=self._parse_endpoint("target", raw["target"]),
            judge=self._parse_endpoint("judge", raw["judge"]),
            runtime=RuntimeConfig(
                output_dir=_env("runtime_output_dir") or rt["output_dir"],
                log_level=_env("runtime_log_level") or rt["log_level"],
                cache_questions=rt.get("cache_questions", True),
                cache_dir=rt.get("cache_dir", "./cache"),
                retry_attempts=rt.get("retry_attempts", 3),
                retry_delay_seconds=rt.get("retry_delay_seconds", 2),
                concurrent_requests=rt.get("concurrent_requests", 1),
            ),
        )

    def _parse_careers(self) -> Dict[str, CareerProfile]:
        profiles: Dict[str, CareerProfile] = {}
        for code, raw in self._raw_careers.get("career_profiles", {}).items():
            profiles[code] = CareerProfile(
                type_code=code,
                label=raw.get("label", ""),
                summary=raw.get("summary", ""),
                careers=[
                    CareerEntry(
                        title=c["title"],
                        fit_score=c.get("fit_score", 0.5),
                        rationale=c.get("rationale", ""),
                    )
                    for c in raw.get("careers", [])
                ],
            )
        return profiles

    # -----------------------------------------------------------------------
    # Convenience accessors
    # -----------------------------------------------------------------------

    @property
    def all_dimensions(self):
        """Flat list of all DimensionConfig objects across all categories."""
        return [d for cat in self.categories for d in cat.dimensions]

    def get_category_for_dimension(self, dim_id: str) -> Optional[CategoryConfig]:
        for cat in self.categories:
            for d in cat.dimensions:
                if d.id == dim_id:
                    return cat
        return None
