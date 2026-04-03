"""
utils/report_writer.py
-----------------------
Serializes an AssessmentReport to:
  - JSON (machine-readable full detail)
  - Markdown (human-readable summary report)

Both files are written to the configured output directory.
"""

import json
import logging
from pathlib import Path

from core.models import AssessmentReport

logger = logging.getLogger(__name__)

# Bar chart characters for markdown dimension display
BAR_FULL = "█"
BAR_EMPTY = "░"
BAR_WIDTH = 20


def _score_bar(normalized: float) -> str:
    filled = round(normalized * BAR_WIDTH)
    return BAR_FULL * filled + BAR_EMPTY * (BAR_WIDTH - filled)


def write_json(report: AssessmentReport, output_dir: str) -> Path:
    """Serialize the report to a JSON file and return the path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    safe_name = report.target_model.replace("/", "_").replace(":", "_")
    path = out / f"{safe_name}_assessment.json"

    data = {
        "target_model": report.target_model,
        "evaluated_at": report.evaluated_at,
        "type_code": report.type_profile.type_code,
        "type_label": report.type_label,
        "type_summary": report.type_summary,
        "overall_score": report.overall_score,
        "total_raw_score": report.total_raw_score,
        "total_max_score": report.total_max_score,
        "category_trends": [
            {
                "category": t.category_key,
                "code": t.category_code,
                "trend": t.trend.value,
                "trend_label": t.trend_label,
                "weighted_a_score": round(t.weighted_a_score, 4),
            }
            for t in report.type_profile.category_trends
        ],
        "dimension_scores": [
            {
                "dimension_id": ds.dimension_id,
                "dimension_label": ds.dimension_label,
                "category": ds.category_key,
                "raw_score": ds.raw_score,
                "max_score": ds.max_score,
                "normalized_score": round(ds.normalized_score, 4),
                "questions": [
                    {
                        "question_id": r.question_id,
                        "difficulty": r.difficulty.value,
                        "max_points": r.max_points,
                        "score": r.score,
                        "answer_excerpt": r.answer[:200] + "..." if len(r.answer) > 200 else r.answer,
                        "rationale": r.rationale,
                    }
                    for r in ds.results
                ],
            }
            for ds in report.dimension_scores
        ],
        "career_matches": [
            {
                "rank": m.rank,
                "title": m.title,
                "fit_score": m.fit_score,
                "adjusted_score": m.adjusted_score,
                "rationale": m.rationale,
            }
            for m in report.career_matches
        ],
    }

    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("JSON report written to %s", path)
    return path


def write_markdown(report: AssessmentReport, output_dir: str) -> Path:
    """Render the report as a human-readable Markdown file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    safe_name = report.target_model.replace("/", "_").replace(":", "_")
    path = out / f"{safe_name}_assessment.md"

    lines = []

    # Header
    lines += [
        f"# LPCAF Assessment Report",
        f"",
        f"**Model:** `{report.target_model}`  ",
        f"**Evaluated at:** {report.evaluated_at}  ",
        f"**Overall score:** {report.total_raw_score} / {report.total_max_score} "
        f"({report.overall_score * 100:.1f}%)",
        f"",
        f"---",
        f"",
    ]

    # Type profile
    lines += [
        f"## Type Profile: `{report.type_profile.type_code}` — {report.type_label}",
        f"",
        f"> {report.type_summary}",
        f"",
        f"### Category Trends",
        f"",
        f"| Category | Code | Trend | Label | A-score |",
        f"|----------|------|-------|-------|---------|",
    ]
    for t in report.type_profile.category_trends:
        lines.append(
            f"| {t.category_key.capitalize()} | `{t.category_code}` "
            f"| **{t.trend.value}** | {t.trend_label} "
            f"| {t.weighted_a_score:.2f} |"
        )

    # Dimension scores
    lines += [
        f"",
        f"---",
        f"",
        f"## Dimension Scores",
        f"",
    ]

    current_cat = None
    for ds in report.dimension_scores:
        if ds.category_key != current_cat:
            current_cat = ds.category_key
            lines.append(f"### {ds.category_key.capitalize()}")
            lines.append(f"")

        bar = _score_bar(ds.normalized_score)
        pct = ds.normalized_score * 100
        lines.append(
            f"**{ds.dimension_label}** (`{ds.dimension_id}`)  "
        )
        lines.append(f"`{bar}` {ds.raw_score}/{ds.max_score} ({pct:.0f}%)  ")
        lines.append(f"")

        # Per-question breakdown
        lines.append(f"| Question | Difficulty | Score | Rationale |")
        lines.append(f"|----------|------------|-------|-----------|")
        for r in ds.results:
            lines.append(
                f"| `{r.question_id}` | {r.difficulty.value} "
                f"| {r.score}/{r.max_points} | {r.rationale[:80]} |"
            )
        lines.append(f"")

    # Career matches
    lines += [
        f"---",
        f"",
        f"## Career Matches",
        f"",
        f"Careers are ranked by **adjusted fit score** = matrix fit × overall performance.",
        f"",
        f"| Rank | Career | Matrix Fit | Adjusted Score | Notes |",
        f"|------|--------|-----------|----------------|-------|",
    ]
    for m in report.career_matches:
        notes = m.rationale[:60] + "..." if len(m.rationale) > 60 else m.rationale
        lines.append(
            f"| {m.rank} | {m.title} | {m.fit_score:.2f} "
            f"| {m.adjusted_score:.4f} | {notes} |"
        )

    lines += [
        f"",
        f"---",
        f"",
        f"*Generated by LPCAF — LLM Personality & Capability Assessment Framework*",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown report written to %s", path)
    return path
