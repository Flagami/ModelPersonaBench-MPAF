"""
pipeline/stage3_report.py
--------------------------
Stage 3: Type Resolution, Career Matching & Report Generation

Takes the EvaluationResult from Stage 2 and:
  1. Computes per-category weighted A/B scores from dimension scores.
  2. Resolves each category to its trend (A or B) using the configured threshold.
  3. Builds the 4-letter type code (e.g. "CABA").
  4. Looks up the type code in the career matrix.
  5. Ranks careers by adjusted fit score (matrix_fit × overall_performance).
  6. Assembles the final AssessmentReport.
"""

import logging
from typing import Dict, List

from config.loader import AppConfig, CategoryConfig
from core.models import (
    AssessmentReport,
    CareerMatch,
    CategoryTrend,
    DimensionScore,
    EvaluationResult,
    Trend,
    TypeProfile,
)

logger = logging.getLogger(__name__)


class TypeResolver:
    """
    Resolves category-level A/B trends from dimension scores.

    For each category, each sub-dimension contributes to a weighted A score:
        category_a_score = Σ (dim.normalized_score × dim.trend_a_weight) / Σ trend_a_weight

    If the resulting weighted A proportion exceeds the threshold → Trend A, else Trend B.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.threshold = config._raw_dimensions.get("type_resolution", {}).get("threshold", 0.5)

    def resolve(self, evaluation: EvaluationResult) -> TypeProfile:
        # Build a lookup from dimension_id → DimensionScore
        score_map: Dict[str, DimensionScore] = {
            ds.dimension_id: ds for ds in evaluation.dimension_scores
        }

        category_trends: List[CategoryTrend] = []

        for category in self.config.categories:
            trend = self._resolve_category(category, score_map)
            category_trends.append(trend)
            logger.info(
                "Category %s → Trend %s (%s) | weighted_a=%.3f",
                category.code,
                trend.trend.value,
                trend.trend_label,
                trend.weighted_a_score,
            )

        # Build the full descriptive type code (e.g. "CABAEARA") for display,
        # and also a compact lookup key (e.g. "CABA") for the career matrix.
        # Full format: each category initial + trend letter, e.g. C→A, B→A, E→B, R→A = "CABAEBRА"
        # Compact format: category initial + trend letter only, e.g. "CABA"
        # The career matrix uses compact keys, so we store compact for lookup.
        type_code = "".join(
            f"{cat.code}{t.trend.value}"
            for cat, t in zip(self.config.categories, category_trends)
        )

        return TypeProfile(type_code=type_code, category_trends=category_trends)

    def _resolve_category(
        self, category: CategoryConfig, score_map: Dict[str, DimensionScore]
    ) -> CategoryTrend:
        """Compute the weighted A proportion for a category."""
        total_a_weight = sum(d.trend_a_weight for d in category.dimensions)

        if total_a_weight == 0:
            weighted_a = 0.5  # neutral fallback
        else:
            weighted_a_sum = sum(
                score_map[d.id].normalized_score * d.trend_a_weight
                for d in category.dimensions
                if d.id in score_map
            )
            # Normalize against total possible A weight contribution
            max_possible_a = sum(
                d.trend_a_weight
                for d in category.dimensions
                if d.id in score_map
            )
            weighted_a = weighted_a_sum / max_possible_a if max_possible_a > 0 else 0.5

        if weighted_a >= self.threshold:
            trend = Trend.A
            trend_label = category.trend_a_label
        else:
            trend = Trend.B
            trend_label = category.trend_b_label

        return CategoryTrend(
            category_key=category.key,
            category_code=category.code,
            trend=trend,
            trend_label=trend_label,
            weighted_a_score=weighted_a,
        )


class CareerMatcher:
    """
    Maps a TypeProfile to a ranked list of career matches.
    Adjusted score = matrix_fit_score × overall_performance_score.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def match(self, type_profile: TypeProfile, overall_score: float) -> List[CareerMatch]:
        type_code = type_profile.type_code
        profile = self.config.careers.get(type_code)

        if not profile:
            logger.warning("No career profile found for type code: %s. Falling back.", type_code)
            # Attempt a partial match: try dropping the last pair
            profile = self._fuzzy_match(type_code)

        if not profile:
            return []

        matches: List[CareerMatch] = []
        for rank, career in enumerate(sorted(profile.careers, key=lambda c: c.fit_score, reverse=True), start=1):
            adjusted = career.fit_score * overall_score
            matches.append(
                CareerMatch(
                    rank=rank,
                    title=career.title,
                    fit_score=career.fit_score,
                    adjusted_score=round(adjusted, 4),
                    rationale=career.rationale,
                )
            )

        return matches

    def _fuzzy_match(self, type_code: str) -> object:
        """
        Fuzzy fallback: find the career profile with the most matching
        category-trend pairs.
        """
        best = None
        best_score = -1
        for code, profile in self.config.careers.items():
            # Compare pair by pair (e.g. "CA" matches "CA")
            matches = sum(
                1
                for i in range(0, min(len(type_code), len(code)), 2)
                if type_code[i:i+2] == code[i:i+2]
            )
            if matches > best_score:
                best_score = matches
                best = profile
        return best


class ReportBuilder:
    """Assembles the final AssessmentReport from all pipeline outputs."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.resolver = TypeResolver(config)
        self.matcher = CareerMatcher(config)

    def build(self, evaluation: EvaluationResult) -> AssessmentReport:
        # Resolve type
        type_profile = self.resolver.resolve(evaluation)
        logger.info("Resolved type code: %s", type_profile.type_code)

        # Look up profile metadata
        career_profile = self.config.careers.get(type_profile.type_code)
        type_label = career_profile.label if career_profile else "Unknown Type"
        type_summary = career_profile.summary if career_profile else ""

        # Match careers
        overall_score = evaluation.overall_normalized_score
        career_matches = self.matcher.match(type_profile, overall_score)

        return AssessmentReport(
            target_model=evaluation.target_model,
            evaluated_at=evaluation.evaluated_at,
            type_profile=type_profile,
            type_label=type_label,
            type_summary=type_summary,
            dimension_scores=evaluation.dimension_scores,
            overall_score=round(overall_score, 4),
            total_raw_score=evaluation.total_raw_score,
            total_max_score=evaluation.total_max_score,
            career_matches=career_matches,
        )
