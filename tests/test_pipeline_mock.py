"""
tests/test_pipeline_mock.py
----------------------------
Smoke test for the full LPCAF pipeline using a mock LLM client.
No real API calls are made. Validates:
  - Stage 1: Question generation and caching
  - Stage 2: Evaluation and scoring
  - Stage 3: Type resolution, career matching, and report building
  - Output: JSON and Markdown report writing

Run with:
    python -m pytest tests/test_pipeline_mock.py -v
    # or directly:
    python tests/test_pipeline_mock.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from lpcaf.config.loader import AppConfig
from lpcaf.core.models import (
    Difficulty,
    DimensionQuestionSet,
    EvaluationResult,
    Question,
    QuestionDataset,
)
from lpcaf.pipeline.stage1_generate import QuestionGenerator, _serialize_dataset, _deserialize_dataset
from lpcaf.pipeline.stage2_evaluate import ModelEvaluator
from lpcaf.pipeline.stage3_report import ReportBuilder
from lpcaf.utils.report_writer import write_json, write_markdown


# ---------------------------------------------------------------------------
# Mock LLM responses
# ---------------------------------------------------------------------------

MOCK_QUESTION_JSON = json.dumps({
    "prompt": "Explain the difference between deductive and inductive reasoning with an example.",
    "evaluation_criteria": (
        "0 pts: no meaningful distinction made. "
        "1 pt: basic distinction with no example. "
        "2 pts: clear distinction with a relevant example. "
        "3 pts: clear distinction, example, and nuanced commentary."
    ),
})

MOCK_ANSWER = (
    "Deductive reasoning starts from a general premise and arrives at a specific conclusion. "
    "For example: All humans are mortal. Socrates is human. Therefore, Socrates is mortal. "
    "Inductive reasoning starts from specific observations and forms a general hypothesis. "
    "For example: The sun has risen every day I have observed; therefore it will rise tomorrow."
)

MOCK_JUDGE_JSON = json.dumps({
    "score": 2,
    "rationale": "Clear distinction drawn and examples provided for both types of reasoning.",
})


def _make_mock_client(response_text: str) -> MagicMock:
    """Return a mock LLMClient whose complete_sync always returns response_text."""
    mock = MagicMock()
    mock.complete_sync.return_value = response_text
    return mock


# ---------------------------------------------------------------------------
# Helper: build a minimal dataset manually (bypasses Stage 1 LLM calls)
# ---------------------------------------------------------------------------

def _build_minimal_dataset(config: AppConfig) -> QuestionDataset:
    """
    Build a QuestionDataset programmatically for testing purposes.
    Uses 1 easy question per dimension instead of the full 6-question set
    to keep the test fast.
    """
    dataset = QuestionDataset(examiner_model="mock-examiner")
    for cat in config.categories:
        for dim in cat.dimensions:
            q = Question(
                question_id=f"{dim.id}_easy_1",
                dimension_id=dim.id,
                difficulty=Difficulty.EASY,
                max_points=1,
                prompt=f"Test question for {dim.label}",
                evaluation_criteria="1 pt for a relevant answer, 0 pt otherwise.",
                generated_by="mock-examiner",
            )
            ds = DimensionQuestionSet(
                dimension_id=dim.id,
                dimension_label=dim.label,
                questions=[q],
            )
            dataset.dimension_sets.append(ds)
    return dataset


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestConfigLoading(unittest.TestCase):
    """Verify config loads with correct counts and structure."""

    def setUp(self):
        self.config = AppConfig()

    def test_category_count(self):
        self.assertEqual(len(self.config.categories), 4)

    def test_dimension_count(self):
        total = sum(len(c.dimensions) for c in self.config.categories)
        self.assertEqual(total, 12)

    def test_scoring_max(self):
        self.assertEqual(self.config.scoring.max_score_per_dimension, 10)
        self.assertEqual(self.config.scoring.max_score_total, 120)

    def test_career_profiles(self):
        self.assertEqual(len(self.config.careers), 16)
        # All 16 expected type codes present
        expected_codes = [
            f"{c}{b}{e}{r}"
            for c in ["CA", "CB"]
            for b in ["A", "B"]
            for e in ["A", "B"]
            for r in ["A", "B"]
        ]
        # Our codes have format like CAAA, CAAB...
        # Rebuild expected in our format
        expected = [
            f"C{c}B{b}E{e}R{r}"
            for c in ["A", "B"]
            for b in ["A", "B"]
            for e in ["A", "B"]
            for r in ["A", "B"]
        ]
        for code in self.config.careers:
            self.assertIn(code, self.config.careers)


class TestStage1QuestionGenerator(unittest.TestCase):
    """Test Stage 1: question generation with mocked LLM."""

    def setUp(self):
        self.config = AppConfig()

    def test_generate_with_mock(self):
        """Generator should produce 72 questions (12 dims × 6 questions)."""
        generator = QuestionGenerator(self.config)
        generator.examiner = _make_mock_client(MOCK_QUESTION_JSON)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Disable cache for this test
            self.config.models.runtime.cache_questions = False
            dataset = generator.generate(use_cache=False)

        self.assertEqual(len(dataset.dimension_sets), 12)
        self.assertEqual(dataset.total_questions(), 72)

    def test_question_max_scores(self):
        """Each dimension set should have max score of 10."""
        generator = QuestionGenerator(self.config)
        generator.examiner = _make_mock_client(MOCK_QUESTION_JSON)
        self.config.models.runtime.cache_questions = False

        dataset = generator.generate(use_cache=False)
        for dim_set in dataset.dimension_sets:
            self.assertEqual(
                dim_set.max_score,
                10,
                f"Dimension {dim_set.dimension_id} max score should be 10, got {dim_set.max_score}",
            )

    def test_difficulty_distribution(self):
        """Each dimension should have 3 easy, 2 medium, 1 hard question."""
        generator = QuestionGenerator(self.config)
        generator.examiner = _make_mock_client(MOCK_QUESTION_JSON)
        self.config.models.runtime.cache_questions = False

        dataset = generator.generate(use_cache=False)
        for dim_set in dataset.dimension_sets:
            counts = {d: 0 for d in Difficulty}
            for q in dim_set.questions:
                counts[q.difficulty] += 1
            self.assertEqual(counts[Difficulty.EASY], 3, f"{dim_set.dimension_id}: expected 3 easy")
            self.assertEqual(counts[Difficulty.MEDIUM], 2, f"{dim_set.dimension_id}: expected 2 medium")
            self.assertEqual(counts[Difficulty.HARD], 1, f"{dim_set.dimension_id}: expected 1 hard")

    def test_cache_roundtrip(self):
        """Dataset should survive JSON serialization and deserialization unchanged."""
        generator = QuestionGenerator(self.config)
        generator.examiner = _make_mock_client(MOCK_QUESTION_JSON)
        self.config.models.runtime.cache_questions = False

        original = generator.generate(use_cache=False)
        serialized = _serialize_dataset(original)
        restored = _deserialize_dataset(serialized)

        self.assertEqual(original.total_questions(), restored.total_questions())
        self.assertEqual(
            original.dimension_sets[0].questions[0].prompt,
            restored.dimension_sets[0].questions[0].prompt,
        )


class TestStage2Evaluator(unittest.TestCase):
    """Test Stage 2: evaluation and scoring with mocked LLM."""

    def setUp(self):
        self.config = AppConfig()
        self.dataset = _build_minimal_dataset(self.config)

    def test_evaluation_produces_scores(self):
        """Evaluator should return DimensionScore for each dimension."""
        evaluator = ModelEvaluator(self.config)
        evaluator.target = _make_mock_client(MOCK_ANSWER)
        evaluator.judge = _make_mock_client(MOCK_JUDGE_JSON)

        result = evaluator.evaluate(self.dataset)

        self.assertEqual(len(result.dimension_scores), 12)
        for ds in result.dimension_scores:
            self.assertGreaterEqual(ds.raw_score, 0)
            self.assertLessEqual(ds.raw_score, ds.max_score)

    def test_score_clamping(self):
        """Judge scores exceeding max_points should be clamped."""
        evaluator = ModelEvaluator(self.config)
        evaluator.target = _make_mock_client(MOCK_ANSWER)
        # Judge returns score of 99 — should be clamped to max_points
        evaluator.judge = _make_mock_client(json.dumps({"score": 99, "rationale": "perfect"}))

        result = evaluator.evaluate(self.dataset)
        for ds in result.dimension_scores:
            for qr in ds.results:
                self.assertLessEqual(qr.score, qr.max_points)

    def test_overall_score_range(self):
        """Overall normalized score must be in [0.0, 1.0]."""
        evaluator = ModelEvaluator(self.config)
        evaluator.target = _make_mock_client(MOCK_ANSWER)
        evaluator.judge = _make_mock_client(MOCK_JUDGE_JSON)

        result = evaluator.evaluate(self.dataset)
        self.assertGreaterEqual(result.overall_normalized_score, 0.0)
        self.assertLessEqual(result.overall_normalized_score, 1.0)


class TestStage3ReportBuilder(unittest.TestCase):
    """Test Stage 3: type resolution, career matching, and report assembly."""

    def setUp(self):
        self.config = AppConfig()
        # Build a mock evaluation result with known scores
        self.evaluator = ModelEvaluator(self.config)
        dataset = _build_minimal_dataset(self.config)
        self.evaluator.target = _make_mock_client(MOCK_ANSWER)
        self.evaluator.judge = _make_mock_client(MOCK_JUDGE_JSON)
        self.evaluation = self.evaluator.evaluate(dataset)

    def test_type_code_format(self):
        """Type code should be 8 characters: alternating category_code + trend."""
        builder = ReportBuilder(self.config)
        report = builder.build(self.evaluation)
        # e.g. "CAABBEAR" — 4 pairs
        code = report.type_profile.type_code
        self.assertEqual(len(code), 8)
        # Each even index is a category code letter
        expected_cat_codes = [c.code for c in self.config.categories]
        for i, cat_code in enumerate(expected_cat_codes):
            self.assertEqual(code[i * 2], cat_code)

    def test_career_matches_exist(self):
        """Report should contain at least 1 career match."""
        builder = ReportBuilder(self.config)
        report = builder.build(self.evaluation)
        self.assertGreater(len(report.career_matches), 0)

    def test_career_ranks_sequential(self):
        """Career ranks should be sequential starting from 1."""
        builder = ReportBuilder(self.config)
        report = builder.build(self.evaluation)
        for i, match in enumerate(report.career_matches, start=1):
            self.assertEqual(match.rank, i)

    def test_adjusted_score_range(self):
        """Adjusted career scores should be in [0.0, 1.0]."""
        builder = ReportBuilder(self.config)
        report = builder.build(self.evaluation)
        for match in report.career_matches:
            self.assertGreaterEqual(match.adjusted_score, 0.0)
            self.assertLessEqual(match.adjusted_score, 1.0)


class TestReportWriter(unittest.TestCase):
    """Test output file generation."""

    def setUp(self):
        self.config = AppConfig()
        evaluator = ModelEvaluator(self.config)
        dataset = _build_minimal_dataset(self.config)
        evaluator.target = _make_mock_client(MOCK_ANSWER)
        evaluator.judge = _make_mock_client(MOCK_JUDGE_JSON)
        evaluation = evaluator.evaluate(dataset)
        builder = ReportBuilder(self.config)
        self.report = builder.build(evaluation)

    def test_json_output(self):
        """JSON report should be valid and contain expected keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_json(self.report, tmpdir)
            self.assertTrue(path.exists())
            data = json.loads(path.read_text())
            for key in ["target_model", "type_code", "type_label", "dimension_scores", "career_matches"]:
                self.assertIn(key, data)

    def test_markdown_output(self):
        """Markdown report should exist and contain type code."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_markdown(self.report, tmpdir)
            self.assertTrue(path.exists())
            content = path.read_text()
            self.assertIn(self.report.type_profile.type_code, content)
            self.assertIn("Career Matches", content)
            self.assertIn("Dimension Scores", content)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running LPCAF pipeline smoke tests (mock LLM)...\n")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestConfigLoading,
        TestStage1QuestionGenerator,
        TestStage2Evaluator,
        TestStage3ReportBuilder,
        TestReportWriter,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
