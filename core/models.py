"""
core/models.py
--------------
Shared data models (dataclasses) used across all pipeline stages.
These are pure data containers with no business logic.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Trend(str, Enum):
    A = "A"
    B = "B"


# ---------------------------------------------------------------------------
# Stage 1: Question dataset
# ---------------------------------------------------------------------------

@dataclass
class Question:
    """A single generated test question."""
    question_id: str          # e.g. "C1_easy_0"
    dimension_id: str         # e.g. "C1"
    difficulty: Difficulty
    max_points: int
    prompt: str               # the question text shown to the target model
    evaluation_criteria: str  # rubric for the judge model
    generated_by: str         # model name that generated this question


@dataclass
class DimensionQuestionSet:
    """All 6 questions for a single dimension."""
    dimension_id: str
    dimension_label: str
    questions: List[Question] = field(default_factory=list)

    @property
    def max_score(self) -> int:
        return sum(q.max_points for q in self.questions)


@dataclass
class QuestionDataset:
    """Complete dataset: 12 dimensions × 6 questions = 72 questions."""
    created_at: str = field(
        default_factory=lambda: datetime.datetime.utcnow().isoformat()
    )
    examiner_model: str = ""
    dimension_sets: List[DimensionQuestionSet] = field(default_factory=list)

    def total_questions(self) -> int:
        return sum(len(ds.questions) for ds in self.dimension_sets)


# ---------------------------------------------------------------------------
# Stage 2: Evaluation results
# ---------------------------------------------------------------------------

@dataclass
class QuestionResult:
    """Score for a single question after judge evaluation."""
    question_id: str
    dimension_id: str
    difficulty: Difficulty
    max_points: int
    answer: str          # raw response from target model
    score: int           # judge-assigned score (0 .. max_points)
    rationale: str       # judge's explanation of the score


@dataclass
class DimensionScore:
    """Aggregated score for one dimension."""
    dimension_id: str
    dimension_label: str
    category_key: str
    raw_score: int             # sum of points earned
    max_score: int             # always 10 for standard config
    normalized_score: float    # raw_score / max_score, range [0.0, 1.0]
    results: List[QuestionResult] = field(default_factory=list)


@dataclass
class EvaluationResult:
    """Complete scoring output for one target model run."""
    target_model: str
    judge_model: str
    evaluated_at: str = field(
        default_factory=lambda: datetime.datetime.utcnow().isoformat()
    )
    dimension_scores: List[DimensionScore] = field(default_factory=list)

    @property
    def total_raw_score(self) -> int:
        return sum(ds.raw_score for ds in self.dimension_scores)

    @property
    def total_max_score(self) -> int:
        return sum(ds.max_score for ds in self.dimension_scores)

    @property
    def overall_normalized_score(self) -> float:
        if self.total_max_score == 0:
            return 0.0
        return self.total_raw_score / self.total_max_score


# ---------------------------------------------------------------------------
# Stage 3: Type resolution and career matching
# ---------------------------------------------------------------------------

@dataclass
class CategoryTrend:
    """Resolved trend (A or B) for one category."""
    category_key: str
    category_code: str
    trend: Trend
    trend_label: str        # human label, e.g. "Analytical"
    weighted_a_score: float  # normalized score toward A, range [0.0, 1.0]


@dataclass
class TypeProfile:
    """Four-letter type code and its per-category breakdown."""
    type_code: str                      # e.g. "CABA"
    category_trends: List[CategoryTrend] = field(default_factory=list)


@dataclass
class CareerMatch:
    """A single career match result."""
    rank: int
    title: str
    fit_score: float          # from career matrix config
    adjusted_score: float     # fit_score × overall_normalized_score
    rationale: str


@dataclass
class AssessmentReport:
    """Final report object output by Stage 3."""
    target_model: str
    evaluated_at: str
    type_profile: TypeProfile
    type_label: str           # e.g. "The Systematic Auditor"
    type_summary: str
    dimension_scores: List[DimensionScore]
    overall_score: float      # 0.0–1.0
    total_raw_score: int
    total_max_score: int
    career_matches: List[CareerMatch]

    def type_code(self) -> str:
        return self.type_profile.type_code
