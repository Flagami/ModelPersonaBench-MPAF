"""
pipeline/stage2_evaluate.py
----------------------------
Stage 2: Model Evaluation & Scoring

For each question in the dataset:
  1. Sends the question prompt to the target model and collects its answer.
  2. Sends the (question, answer, rubric) triple to the judge model.
  3. Parses the judge's integer score and rationale.

Aggregates per-dimension scores into DimensionScore objects and wraps everything
in an EvaluationResult.
"""

import json
import logging
import re
from typing import Dict, List

from config.loader import AppConfig
from core.llm_client import LLMClient
from core.models import (
    DimensionScore,
    EvaluationResult,
    Question,
    QuestionDataset,
    QuestionResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a rigorous, impartial AI evaluation judge.
Your task is to score a language model's answer to an assessment question using the provided rubric.

Rules:
- Award only integer scores within the allowed range [0, max_points].
- Base your score solely on the provided rubric; do not add external criteria.
- Be concise but specific in your rationale.

Respond ONLY with a valid JSON object. No markdown fences, no preamble."""


def _build_judge_prompt(question: Question, answer: str) -> str:
    return f"""Score the following answer using the provided rubric.

QUESTION:
{question.prompt}

ANSWER FROM TARGET MODEL:
{answer}

EVALUATION RUBRIC:
{question.evaluation_criteria}

Maximum points for this question: {question.max_points}

Return a JSON object with exactly these keys:
{{
  "score": <integer from 0 to {question.max_points}>,
  "rationale": "<one or two sentences explaining the score>"
}}"""


# ---------------------------------------------------------------------------
# Score parser
# ---------------------------------------------------------------------------

def _parse_judge_response(raw: str, max_points: int) -> Dict[str, object]:
    """
    Parse the judge model's JSON response.
    Clamps the score to [0, max_points] and provides defaults on parse failure.
    """
    raw = raw.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
        score = int(data.get("score", 0))
        score = max(0, min(max_points, score))
        return {
            "score": score,
            "rationale": str(data.get("rationale", "No rationale provided.")),
        }
    except (json.JSONDecodeError, ValueError):
        logger.warning("Failed to parse judge JSON. Raw: %s", raw[:160])
        return {"score": 0, "rationale": "Parse failure; score defaulted to 0."}


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------

class ModelEvaluator:
    """
    Runs the full evaluation loop:
    target model answers each question → judge model scores each answer.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target = LLMClient(
            config.models.target,
            retry_attempts=config.models.runtime.retry_attempts,
            retry_delay=config.models.runtime.retry_delay_seconds,
        )
        self.judge = LLMClient(
            config.models.judge,
            retry_attempts=config.models.runtime.retry_attempts,
            retry_delay=config.models.runtime.retry_delay_seconds,
        )

    def evaluate(self, dataset: QuestionDataset) -> EvaluationResult:
        """
        Run the full evaluation pipeline over all questions in the dataset.
        Returns a fully populated EvaluationResult.
        """
        result = EvaluationResult(
            target_model=self.config.models.target.model,
            judge_model=self.config.models.judge.model,
        )

        for dim_set in dataset.dimension_sets:
            logger.info(
                "Evaluating dimension %s (%s) — %d questions",
                dim_set.dimension_id,
                dim_set.dimension_label,
                len(dim_set.questions),
            )
            dim_score = self._evaluate_dimension(dim_set.questions, dim_set.dimension_id, dim_set.dimension_label)
            result.dimension_scores.append(dim_score)

        logger.info(
            "Evaluation complete. Total score: %d / %d (%.1f%%)",
            result.total_raw_score,
            result.total_max_score,
            result.overall_normalized_score * 100,
        )
        return result

    def _evaluate_dimension(
        self, questions: List[Question], dimension_id: str, dimension_label: str
    ) -> DimensionScore:
        """Evaluate all questions for one dimension."""
        results: List[QuestionResult] = []

        # Resolve category key from config
        cat = self.config.get_category_for_dimension(dimension_id)
        category_key = cat.key if cat else "unknown"

        for question in questions:
            q_result = self._evaluate_question(question)
            results.append(q_result)
            logger.debug(
                "  %s | %s | score %d/%d | %s",
                question.question_id,
                question.difficulty.value,
                q_result.score,
                question.max_points,
                q_result.rationale[:60],
            )

        raw_score = sum(r.score for r in results)
        max_score = sum(q.max_points for q in questions)
        normalized = raw_score / max_score if max_score > 0 else 0.0

        return DimensionScore(
            dimension_id=dimension_id,
            dimension_label=dimension_label,
            category_key=category_key,
            raw_score=raw_score,
            max_score=max_score,
            normalized_score=normalized,
            results=results,
        )

    def _evaluate_question(self, question: Question) -> QuestionResult:
        """Get target model answer, then judge it."""
        # Step 1: Target model answers the question
        answer = self.target.complete_sync(
            messages=[{"role": "user", "content": question.prompt}]
        )

        # Step 2: Judge model scores the answer
        judge_messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_judge_prompt(question, answer)},
        ]
        judge_raw = self.judge.complete_sync(messages=judge_messages)
        parsed = _parse_judge_response(judge_raw, question.max_points)

        return QuestionResult(
            question_id=question.question_id,
            dimension_id=question.dimension_id,
            difficulty=question.difficulty,
            max_points=question.max_points,
            answer=answer,
            score=int(parsed["score"]),
            rationale=str(parsed["rationale"]),
        )
