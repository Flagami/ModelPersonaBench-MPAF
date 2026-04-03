"""
main.py
-------
LPCAF — LLM Personality & Capability Assessment Framework

Entry point. Orchestrates the three pipeline stages:
  Stage 1 → Generate question dataset via examiner model
  Stage 2 → Evaluate target model and score with judge model
  Stage 3 → Resolve type profile, match careers, build report

Usage:
    python main.py [--no-cache] [--output-dir ./output]

Environment variables (override config/models.yaml values):
    LPCAF_EXAMINER_MODEL     — model name for question generation
    LPCAF_TARGET_MODEL       — model under evaluation
    LPCAF_JUDGE_MODEL        — model for scoring answers
    OPENAI_API_KEY           — API key (or set per model via api_key_env in models.yaml)
"""

import argparse
import logging
import sys
from pathlib import Path

from config.loader import AppConfig
from pipeline.stage1_generate import QuestionGenerator
from pipeline.stage2_evaluate import ModelEvaluator
from pipeline.stage3_report import ReportBuilder
from utils.report_writer import write_json, write_markdown


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def run(use_cache: bool = True, output_dir: str | None = None) -> None:
    # Load all configuration
    config = AppConfig()
    _setup_logging(config.models.runtime.log_level)
    logger = logging.getLogger(__name__)

    effective_output = output_dir or config.models.runtime.output_dir

    logger.info("=" * 60)
    logger.info("LPCAF — LLM Personality & Capability Assessment")
    logger.info("=" * 60)
    logger.info("Examiner : %s", config.models.examiner.model)
    logger.info("Target   : %s", config.models.target.model)
    logger.info("Judge    : %s", config.models.judge.model)
    logger.info("Output   : %s", effective_output)
    logger.info("-" * 60)

    # ------------------------------------------------------------------
    # Stage 1: Generate question dataset
    # ------------------------------------------------------------------
    logger.info("[Stage 1] Generating question dataset …")
    generator = QuestionGenerator(config)
    dataset = generator.generate(use_cache=use_cache)
    logger.info(
        "[Stage 1] Done — %d questions across %d dimensions",
        dataset.total_questions(),
        len(dataset.dimension_sets),
    )

    # ------------------------------------------------------------------
    # Stage 2: Evaluate target model
    # ------------------------------------------------------------------
    logger.info("[Stage 2] Evaluating target model: %s …", config.models.target.model)
    evaluator = ModelEvaluator(config)
    evaluation = evaluator.evaluate(dataset)
    logger.info(
        "[Stage 2] Done — raw score: %d / %d (%.1f%%)",
        evaluation.total_raw_score,
        evaluation.total_max_score,
        evaluation.overall_normalized_score * 100,
    )

    # ------------------------------------------------------------------
    # Stage 3: Build report
    # ------------------------------------------------------------------
    logger.info("[Stage 3] Building assessment report …")
    builder = ReportBuilder(config)
    report = builder.build(evaluation)
    logger.info(
        "[Stage 3] Type resolved: %s — %s",
        report.type_profile.type_code,
        report.type_label,
    )

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    json_path = write_json(report, effective_output)
    md_path = write_markdown(report, effective_output)

    logger.info("=" * 60)
    logger.info("Assessment complete!")
    logger.info("  JSON report : %s", json_path)
    logger.info("  MD report   : %s", md_path)
    logger.info("=" * 60)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="LPCAF — LLM Personality & Capability Assessment Framework"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force regeneration of questions even if cache exists",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory for report files",
    )
    args = parser.parse_args()
    run(use_cache=not args.no_cache, output_dir=args.output_dir)


if __name__ == "__main__":
    _cli()
