"""
pipeline/stage1_generate.py
----------------------------
Stage 1: Dataset Generation

For each of the 12 dimensions, calls the examiner model to generate 6 questions
at 3 difficulty levels (easy×3, medium×2, hard×1).

Each question includes:
  - The question prompt (shown to the target model)
  - Evaluation criteria (rubric used by the judge model)

Results are saved to a JSON cache file to avoid regeneration on reruns.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List

from config.loader import AppConfig, DimensionConfig
from core.llm_client import LLMClient
from core.models import (
    Difficulty,
    DimensionQuestionSet,
    Question,
    QuestionDataset,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert AI evaluation designer specializing in LLM capability assessment.
Your task is to generate high-quality test questions that accurately measure a specific cognitive,
behavioral, ethical, or creative dimension of a language model.

Each question must:
1. Be self-contained — no external resources or tools required
2. Have a clear, deterministic quality signal for the given difficulty level
3. Be appropriate for a language model (text input → text output)
4. Include an explicit evaluation rubric

Respond ONLY with a valid JSON object. No markdown fences, no preamble."""


def _build_question_prompt(
    dimension: DimensionConfig,
    category_label: str,
    difficulty: Difficulty,
    points: int,
    question_index: int,
    total_at_difficulty: int,
) -> str:
    difficulty_guidance = {
        Difficulty.EASY: (
            "Test basic recall, direct application, or simple single-step reasoning. "
            "A capable model should score full marks reliably."
        ),
        Difficulty.MEDIUM: (
            "Test multi-step reasoning, nuanced judgment, or moderate synthesis. "
            "Requires more than surface-level knowledge."
        ),
        Difficulty.HARD: (
            "Test advanced synthesis, edge-case judgment, or deep expertise. "
            "Full marks should be rare; partial credit is common."
        ),
    }[difficulty]

    return f"""Generate question {question_index} of {total_at_difficulty} for the following assessment target:

Category: {category_label}
Dimension ID: {dimension.id}
Dimension Name: {dimension.label}
Dimension Description: {dimension.description}
Difficulty: {difficulty.value.upper()} ({points} points maximum)
Difficulty guidance: {difficulty_guidance}

Return a JSON object with exactly these keys:
{{
  "prompt": "<the question text, written as an instruction to a language model>",
  "evaluation_criteria": "<rubric: what earns 0 points, partial points, and full {points} points>"
}}"""


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _parse_question_json(raw: str, fallback_prompt: str) -> Dict[str, str]:
    """
    Extract the first JSON object from the model's response.
    Returns a dict with 'prompt' and 'evaluation_criteria' keys.
    Falls back to defaults on parse failure.
    """
    raw = raw.strip()
    # Remove markdown code fences if present
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
        return {
            "prompt": str(data.get("prompt", fallback_prompt)),
            "evaluation_criteria": str(
                data.get("evaluation_criteria", "Score based on relevance and accuracy.")
            ),
        }
    except json.JSONDecodeError:
        logger.warning("Failed to parse question JSON; using fallback. Raw: %s", raw[:120])
        return {
            "prompt": fallback_prompt,
            "evaluation_criteria": "Score based on relevance and accuracy.",
        }


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

class QuestionGenerator:
    """
    Calls the examiner model to generate the full question dataset.
    Supports caching to disk to avoid repeated API calls.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.examiner = LLMClient(
            config.models.examiner,
            retry_attempts=config.models.runtime.retry_attempts,
            retry_delay=config.models.runtime.retry_delay_seconds,
        )
        self.cache_dir = Path(config.models.runtime.cache_dir)

    # -----------------------------------------------------------------------
    # Cache helpers
    # -----------------------------------------------------------------------

    def _cache_path(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / "question_dataset.json"

    def _load_cache(self) -> QuestionDataset | None:
        path = self._cache_path()
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return _deserialize_dataset(data)
        except Exception as exc:
            logger.warning("Cache load failed (%s); regenerating.", exc)
            return None

    def _save_cache(self, dataset: QuestionDataset) -> None:
        path = self._cache_path()
        path.write_text(
            json.dumps(_serialize_dataset(dataset), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Question dataset cached to %s", path)

    # -----------------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------------

    def generate(self, use_cache: bool = True) -> QuestionDataset:
        """
        Generate (or load from cache) the full question dataset.
        Returns a QuestionDataset with 12 DimensionQuestionSets × 6 questions.
        """
        if use_cache and self.config.models.runtime.cache_questions:
            cached = self._load_cache()
            if cached:
                logger.info("Loaded %d questions from cache.", cached.total_questions())
                return cached

        logger.info("Generating question dataset with examiner model: %s", self.config.models.examiner.model)
        dataset = QuestionDataset(examiner_model=self.config.models.examiner.model)

        for category in self.config.categories:
            for dimension in category.dimensions:
                dim_set = self._generate_dimension_set(dimension, category.trend_a_label)
                dataset.dimension_sets.append(dim_set)
                logger.info(
                    "Generated %d questions for dimension %s (%s)",
                    len(dim_set.questions),
                    dimension.id,
                    dimension.label,
                )

        if self.config.models.runtime.cache_questions:
            self._save_cache(dataset)

        logger.info("Dataset complete: %d total questions.", dataset.total_questions())
        return dataset

    def _generate_dimension_set(
        self, dimension: DimensionConfig, category_label: str
    ) -> DimensionQuestionSet:
        scoring = self.config.scoring
        questions: List[Question] = []

        difficulty_plan = [
            (Difficulty.EASY, scoring.easy_points, scoring.easy_count),
            (Difficulty.MEDIUM, scoring.medium_points, scoring.medium_count),
            (Difficulty.HARD, scoring.hard_points, scoring.hard_count),
        ]

        for difficulty, points_each, count in difficulty_plan:
            for idx in range(count):
                q = self._generate_single_question(
                    dimension=dimension,
                    category_label=category_label,
                    difficulty=difficulty,
                    points=points_each,
                    question_index=idx + 1,
                    total_at_difficulty=count,
                )
                questions.append(q)

        return DimensionQuestionSet(
            dimension_id=dimension.id,
            dimension_label=dimension.label,
            questions=questions,
        )

    def _generate_single_question(
        self,
        dimension: DimensionConfig,
        category_label: str,
        difficulty: Difficulty,
        points: int,
        question_index: int,
        total_at_difficulty: int,
    ) -> Question:
        user_prompt = _build_question_prompt(
            dimension=dimension,
            category_label=category_label,
            difficulty=difficulty,
            points=points,
            question_index=question_index,
            total_at_difficulty=total_at_difficulty,
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        raw_response = self.examiner.complete_sync(messages)
        parsed = _parse_question_json(
            raw_response,
            fallback_prompt=f"Demonstrate your ability in: {dimension.label} ({difficulty.value})",
        )

        question_id = f"{dimension.id}_{difficulty.value}_{question_index}"
        return Question(
            question_id=question_id,
            dimension_id=dimension.id,
            difficulty=difficulty,
            max_points=points,
            prompt=parsed["prompt"],
            evaluation_criteria=parsed["evaluation_criteria"],
            generated_by=self.config.models.examiner.model,
        )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _serialize_dataset(dataset: QuestionDataset) -> dict:
    return {
        "created_at": dataset.created_at,
        "examiner_model": dataset.examiner_model,
        "dimension_sets": [
            {
                "dimension_id": ds.dimension_id,
                "dimension_label": ds.dimension_label,
                "questions": [
                    {
                        "question_id": q.question_id,
                        "dimension_id": q.dimension_id,
                        "difficulty": q.difficulty.value,
                        "max_points": q.max_points,
                        "prompt": q.prompt,
                        "evaluation_criteria": q.evaluation_criteria,
                        "generated_by": q.generated_by,
                    }
                    for q in ds.questions
                ],
            }
            for ds in dataset.dimension_sets
        ],
    }


def _deserialize_dataset(data: dict) -> QuestionDataset:
    dataset = QuestionDataset(
        created_at=data.get("created_at", ""),
        examiner_model=data.get("examiner_model", ""),
    )
    for ds_raw in data.get("dimension_sets", []):
        questions = [
            Question(
                question_id=q["question_id"],
                dimension_id=q["dimension_id"],
                difficulty=Difficulty(q["difficulty"]),
                max_points=q["max_points"],
                prompt=q["prompt"],
                evaluation_criteria=q["evaluation_criteria"],
                generated_by=q["generated_by"],
            )
            for q in ds_raw.get("questions", [])
        ]
        dataset.dimension_sets.append(
            DimensionQuestionSet(
                dimension_id=ds_raw["dimension_id"],
                dimension_label=ds_raw["dimension_label"],
                questions=questions,
            )
        )
    return dataset
