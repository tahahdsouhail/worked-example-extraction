#!/usr/bin/env python3
"""
worked_example_pipeline_6_1.py

Standalone pipeline for math-heavy exercise sheets, corriges, and worked examples.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from contracts_6_1 import now_iso
from kg2 import (
    _clean_ocr_artifacts,
    _equation_is_publishable,
    _extract_equations,
    _find_pdfs,
    _fold_text,
    _load_kgocr_index,
    _norm_key,
    _normalized_title_key,
    _pdf_extractor_ready,
    _read_markdown_from_kgocr,
    _read_pdf_to_markdown,
    _sentence_like_segments,
)


WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ0-9\-']+")
PAGE_MARKER_RE = re.compile(r"^\{\d+\}\s*-{3,}\s*$")
EXERCISE_HEAD_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:ex(?:ercice)?|exercise|problem|question|application)"
    r"\s*(?:n[ou°º.]?\s*)?([0-9ivxlcdm]+)?(?:\s*[:.)-]\s*)?(.*)$",
    re.IGNORECASE,
)
SOLUTION_HEAD_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:corrig[ée]|correction|solution|r[ée]ponse|r[ée]solution)"
    r"(?:\s+(?:de|d['’]|du)\s+(?:l['’])?(?:ex(?:ercice)?|question|problem))?"
    r"\s*([0-9ivxlcdm]+)?(?:\s*[:.)-]\s*)?(.*)$",
    re.IGNORECASE,
)
SECTION_HEAD_RE = re.compile(r"^#{1,6}\s+(.*)$")
ENUM_STEP_RE = re.compile(r"^(?:[-*•]\s+|\(?\d{1,2}[.)]\s+|etape\s+\d+\s*[:.-]?\s+)", re.IGNORECASE)
FINAL_ANSWER_RE = re.compile(
    r"\b(?:donc|ainsi|finalement|on obtient|on trouve|la solution(?: est)?|conclusion|hence|therefore|thus)\b",
    re.IGNORECASE,
)
GOAL_RE = re.compile(
    r"\b(?:d[eé]terminer|calculer|trouver|r[eé]soudre|montrer|prouver|d[eé]duire|compute|find|solve|prove|show)\b",
    re.IGNORECASE,
)
GIVEN_RE = re.compile(
    r"\b(?:soit|avec|on consid[eè]re|supposons|suppose that|given|let)\b",
    re.IGNORECASE,
)
NOISE_RE = re.compile(r"(?:cid:\d+|Ã.|â.|ï€|�|Â«|Â»|âˆ|â„|ï‚|ï€«)", re.IGNORECASE)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
    "have", "has", "had", "will", "shall", "would", "could", "should", "where", "when",
    "what", "which", "whose", "about", "through", "between", "there", "their", "them",
    "also", "such", "using", "used", "use", "can", "may", "might", "are", "was", "were",
    "been", "being", "your", "ours", "our", "you", "its", "they", "these", "those",
    "dans", "avec", "pour", "comme", "tout", "toute", "tous", "toutes", "les", "des",
    "une", "un", "est", "sont", "sur", "par", "que", "qui", "dont", "mais", "donc",
    "car", "ainsi", "alors",
}

PROBLEM_TYPE_HINTS: Dict[str, Tuple[str, ...]] = {
    "laplace_transform": ("laplace", "fonction causale", "origine", "transformee"),
    "inverse_laplace": ("transformee inverse", "inverse de laplace", "elements simples", "decompose"),
    "power_series_expansion": ("serie entiere", "developpement", "rayon de convergence", "taylor"),
    "series_convergence": ("serie numerique", "convergence", "somme partielle", "semi-convergence"),
    "comparison_test": ("regle de comparaison", "comparaison", "termes positifs"),
    "ratio_test": ("d'alembert", "d alembert", "rapport", "limite du quotient"),
    "root_test": ("cauchy", "racine n-ieme", "racine nieme"),
    "differential_equation": ("equation differentielle", "edo", "solution generale", "conditions initiales"),
    "integral_evaluation": ("integrale", "integration", "primitive"),
    "sequence_limit": ("suite", "limite", "monotone", "borne"),
    "generic_math": (),
}

COMMON_ERRORS_BY_TYPE: Dict[str, List[str]] = {
    "laplace_transform": [
        "Forgetting the causal unit-step interpretation.",
        "Applying the exponential shift with the wrong sign.",
        "Using an incorrect transform table entry.",
    ],
    "inverse_laplace": [
        "Incorrect partial-fraction decomposition.",
        "Losing constants when decomposing rational terms.",
        "Mapping poles to the wrong inverse transform.",
    ],
    "power_series_expansion": [
        "Dropping the index shift when differentiating or integrating series.",
        "Confusing the radius of convergence with endpoint convergence.",
        "Using the wrong coefficient recurrence.",
    ],
    "series_convergence": [
        "Using a convergence test without checking its assumptions.",
        "Confusing absolute convergence with simple convergence.",
        "Ignoring endpoint behavior or sign alternation.",
    ],
    "comparison_test": [
        "Choosing a comparison sequence with the wrong asymptotic order.",
        "Applying comparison without positivity.",
        "Concluding convergence from an inconclusive bound.",
    ],
    "ratio_test": [
        "Computing the ratio in the wrong order.",
        "Dropping absolute values when required.",
        "Forgetting that the ratio test can be inconclusive at limit 1.",
    ],
    "root_test": [
        "Applying the root test to expressions that are easier with ratios.",
        "Simplifying the nth root incorrectly.",
        "Forgetting the inconclusive limit-1 case.",
    ],
    "differential_equation": [
        "Using the wrong characteristic equation.",
        "Applying initial conditions with a sign error.",
        "Mixing homogeneous and particular-solution terms.",
    ],
    "integral_evaluation": [
        "Losing a constant factor during substitution.",
        "Using the wrong bounds after a change of variable.",
        "Stopping before simplifying the final expression.",
    ],
    "sequence_limit": [
        "Using monotonicity without proving boundedness.",
        "Comparing to a sequence with mismatched asymptotics.",
        "Inferring a limit from a non-rigorous pattern.",
    ],
    "generic_math": [
        "Algebraic sign error in an intermediate step.",
        "Dropping a condition or hypothesis too early.",
        "Presenting a final answer without checking consistency.",
    ],
}

RESULT_CHECKS_BY_TYPE: Dict[str, List[str]] = {
    "laplace_transform": [
        "Check the result against a standard Laplace transform table.",
        "Verify the shift parameter matches the time-domain exponential.",
    ],
    "inverse_laplace": [
        "Recompose the partial fractions to confirm the starting expression.",
        "Check that each term maps to a known inverse transform.",
    ],
    "power_series_expansion": [
        "Verify the first coefficients by direct expansion.",
        "Check the radius of convergence separately from endpoint behavior.",
    ],
    "series_convergence": [
        "Confirm the chosen test applies to the sign and size of the terms.",
        "Check whether absolute convergence was required or only simple convergence.",
    ],
    "comparison_test": [
        "Confirm positivity before applying comparison.",
        "Check the comparison series has a known convergence status.",
    ],
    "ratio_test": [
        "Recompute the ratio limit carefully.",
        "Check whether the limit is below, above, or equal to 1.",
    ],
    "root_test": [
        "Recompute the nth-root simplification carefully.",
        "Check whether the resulting limit is conclusive.",
    ],
    "differential_equation": [
        "Substitute the final expression back into the differential equation.",
        "Check all initial or boundary conditions.",
    ],
    "integral_evaluation": [
        "Differentiate the final primitive to recover the integrand.",
        "Check substitution bounds or constants.",
    ],
    "sequence_limit": [
        "Check the limit against monotonicity and boundedness arguments.",
        "Compare with a simpler asymptotically equivalent sequence.",
    ],
    "generic_math": [
        "Recheck the final algebraic simplification.",
        "Confirm the final answer addresses the original question.",
    ],
}


@dataclass
class ExerciseBlock:
    kind: str
    heading: str
    number: str
    lines: List[str] = field(default_factory=list)


@dataclass
class ExerciseUnit:
    source_pdf: str
    document_class: str
    title: str
    exercise_no: str
    statement_lines: List[str] = field(default_factory=list)
    solution_lines: List[str] = field(default_factory=list)


@dataclass
class WorkedExampleStep:
    step_no: int
    action: str
    text: str
    latex: str = ""
    why: str = ""


@dataclass
class WorkedExampleRecord:
    example_id: str
    title: str
    source_pdf: str
    page_start: Optional[int]
    page_end: Optional[int]
    language: str
    example_type: str
    problem_type: str
    difficulty: str
    document_class: str
    statement_text: str
    statement_latex: str
    givens: List[str]
    goal: str
    concept_refs: List[str]
    prereq_refs: List[str]
    key_equations: List[str]
    solution_steps: List[WorkedExampleStep]
    final_answer_text: str
    final_answer_latex: str
    result_checks: List[str]
    common_errors: List[str]
    error_patterns: List[str]
    tags: List[str]
    quality: Dict[str, Any]
    pdf_extractor: str

    def to_json(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["solution_steps"] = [asdict(step) for step in self.solution_steps]
        return payload


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _slugify(text: str, *, fallback: str = "item") -> str:
    low = _fold_text(str(text or "")).lower()
    low = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
    return low or fallback


def _dedup_texts(values: Sequence[str], *, max_items: int = 999) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        key = _norm_key(text)
        if not text or not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max(1, int(max_items)):
            break
    return out


def _tokenize(text: str) -> List[str]:
    toks = [t.lower() for t in WORD_RE.findall(_fold_text(_clean_ocr_artifacts(text or "")))]
    return [t for t in toks if len(t) >= 3 and t not in STOPWORDS]


def _compact_lines(lines: Sequence[str]) -> str:
    parts: List[str] = []
    for raw in lines:
        line = _clean_ocr_artifacts(str(raw or "")).strip()
        if not line or PAGE_MARKER_RE.match(line):
            continue
        parts.append(line)
    text = "\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _compact_text(text: str) -> str:
    lines = [_clean_ocr_artifacts(x).strip() for x in str(text or "").splitlines()]
    return _compact_lines(lines)


def _noise_score(text: str) -> float:
    clean = str(text or "")
    if not clean:
        return 0.0
    bad_hits = len(NOISE_RE.findall(clean))
    weird_runs = len(re.findall(r"[^\w\s]{4,}", clean))
    lines = max(1, len([ln for ln in clean.splitlines() if ln.strip()]))
    return float((bad_hits + weird_runs) / lines)


def _sentence_pool(text: str, *, max_segments: int = 32) -> List[str]:
    try:
        segs = [str(x).strip() for x in _sentence_like_segments(text, max_segments=max_segments) if str(x).strip()]
    except Exception:
        segs = []
    return _dedup_texts(segs, max_items=max_segments)


def _language_guess(text: str) -> str:
    low = _fold_text(str(text or "")).lower()
    french_hits = sum(1 for tok in ("solution", "exercice", "donc", "ainsi", "soit", "transformee", "serie") if tok in low)
    english_hits = sum(1 for tok in ("solution", "exercise", "therefore", "hence", "given", "transform") if tok in low)
    return "fr" if french_hits >= english_hits else "en"


class TheoryConceptIndex:
    def __init__(self, theory_pack: str):
        self.theory_pack = os.path.abspath(str(theory_pack or ""))
        self.concepts: Dict[str, Dict[str, Any]] = {}
        self._records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        path = self.theory_pack
        if os.path.isdir(path):
            path = os.path.join(path, "tutor_ready.json")
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return

        concepts_raw: Dict[str, Any] = {}
        if isinstance(data, dict) and isinstance(data.get("concepts"), dict):
            concepts_raw = dict(data.get("concepts") or {})
        elif isinstance(data, dict) and isinstance(data.get("concept_universe"), dict):
            concepts_raw = dict(data.get("concept_universe") or {})

        for cid, info in concepts_raw.items():
            if not isinstance(info, dict):
                continue
            concept = dict(info)
            concept.setdefault("concept_id", str(cid))
            self.concepts[str(cid)] = concept

        for cid, concept in self.concepts.items():
            labels = [str(concept.get("name") or concept.get("title") or cid).strip()]
            labels.extend([str(x).strip() for x in list(concept.get("aliases") or []) if str(x).strip()])
            domain_tags = [str(x).strip() for x in list(concept.get("domain_tags") or []) if str(x).strip()]
            tokens = set()
            for label in labels + domain_tags:
                tokens.update(_tokenize(label))
            self._records.append(
                {
                    "cid": cid,
                    "labels": _dedup_texts(labels, max_items=24),
                    "domain_tags": _dedup_texts(domain_tags, max_items=12),
                    "tokens": tokens,
                    "title_key": _normalized_title_key(labels[0] if labels else cid),
                }
            )

    def link_text(self, text: str, *, source_hint: str = "", limit: int = 4) -> List[str]:
        if not self._records:
            return []
        folded = _fold_text(_compact_text(text)).lower()
        folded_compact = re.sub(r"\s+", " ", folded).strip()
        text_tokens = set(_tokenize(folded_compact))
        source_fold = _fold_text(str(source_hint or "")).lower()
        ranked: List[Tuple[float, str]] = []

        for rec in self._records:
            score = 0.0
            for label in rec["labels"]:
                low = _fold_text(label).lower().strip()
                if not low:
                    continue
                if low in folded_compact:
                    score += 6.0 if len(low.split()) >= 2 else 3.0
            shared = rec["tokens"] & text_tokens
            if shared and rec["tokens"]:
                score += 3.0 * (len(shared) / max(1, len(rec["tokens"])))
            for domain in rec["domain_tags"]:
                low = _fold_text(domain).lower().strip()
                if low and low in source_fold:
                    score += 0.8
            if score > 0:
                ranked.append((score, str(rec["cid"])))

        ranked.sort(key=lambda x: (-x[0], x[1]))
        out: List[str] = []
        for score, cid in ranked:
            if score < 1.6:
                continue
            if cid not in out:
                out.append(cid)
            if len(out) >= max(1, int(limit)):
                break
        return out

    def prereqs_for(self, concept_ids: Sequence[str], *, limit: int = 6) -> List[str]:
        out: List[str] = []
        for cid in concept_ids:
            concept = self.concepts.get(str(cid))
            if not concept:
                continue
            for prereq in list(concept.get("prereqs") or []):
                if isinstance(prereq, dict):
                    value = str(prereq.get("id") or prereq.get("name") or "").strip()
                else:
                    value = str(prereq).strip()
                if value:
                    out.append(value)
        return _dedup_texts(out, max_items=limit)


class ExerciseDocumentClassifier:
    def classify(self, pdf_path: Path, md_text: str) -> str:
        stem = _fold_text(pdf_path.stem).lower()
        low = _fold_text(md_text[:8000]).lower()
        scores = Counter()
        if any(tok in stem for tok in ("corrige", "correction", "solution")):
            scores["corrige"] += 4
        if any(tok in stem for tok in ("fiche", "td", "serie", "exercise", "exercice")):
            scores["exercise_sheet"] += 3
        if any(tok in stem for tok in ("chapitre", "cours", "lesson")):
            scores["theory"] += 3
        if re.search(r"\b(?:exercice|exercise|question|problem)\b", low):
            scores["exercise_sheet"] += 2
        if re.search(r"\b(?:corrige|correction|solution|reponse)\b", low):
            scores["corrige"] += 2
        if re.search(r"\b(?:definition|theoreme|theorem|proposition|chapitre)\b", low):
            scores["theory"] += 2
        if scores["exercise_sheet"] and scores["corrige"]:
            scores["mixed"] += scores["exercise_sheet"] + scores["corrige"]
        if not scores:
            return "mixed"
        return max(scores.items(), key=lambda x: (x[1], x[0]))[0]


class ExerciseSegmenter:
    def _clean_lines(self, md_text: str) -> List[str]:
        out: List[str] = []
        for raw in str(md_text or "").splitlines():
            line = _clean_ocr_artifacts(raw).strip()
            if not line or PAGE_MARKER_RE.match(line):
                continue
            out.append(line)
        return out

    def _block_start(self, line: str) -> Optional[Tuple[str, str, str]]:
        ex = EXERCISE_HEAD_RE.match(line)
        if ex:
            return "exercise", str(ex.group(1) or "").strip(), str(ex.group(2) or "").strip()
        sol = SOLUTION_HEAD_RE.match(line)
        if sol:
            return "solution", str(sol.group(1) or "").strip(), str(sol.group(2) or "").strip()
        sec = SECTION_HEAD_RE.match(line)
        if sec:
            return "section", "", str(sec.group(1) or "").strip()
        return None

    def _build_blocks(self, md_text: str) -> List[ExerciseBlock]:
        lines = self._clean_lines(md_text)
        blocks: List[ExerciseBlock] = []
        current = ExerciseBlock(kind="other", heading="", number="", lines=[])

        for line in lines:
            marker = self._block_start(line)
            if marker is not None:
                if current.lines or current.heading:
                    blocks.append(current)
                kind, number, heading = marker
                current = ExerciseBlock(kind=kind, heading=heading or line, number=number, lines=[])
                continue
            current.lines.append(line)

        if current.lines or current.heading:
            blocks.append(current)
        return blocks

    def has_exercise_signal(self, md_text: str) -> bool:
        low = _fold_text(md_text[:6000]).lower()
        return bool(re.search(r"\b(?:exercice|exercise|question|problem|corrige|solution|reponse)\b", low))

    def segment(self, pdf_path: Path, md_text: str, document_class: str) -> List[ExerciseUnit]:
        blocks = self._build_blocks(md_text)
        if not blocks:
            return []

        exercise_positions = [i for i, block in enumerate(blocks) if block.kind == "exercise"]
        solution_positions = [i for i, block in enumerate(blocks) if block.kind == "solution"]

        if exercise_positions:
            return self._units_from_positions(pdf_path, document_class, blocks, exercise_positions)
        if solution_positions:
            return self._units_from_positions(pdf_path, document_class, blocks, solution_positions)
        if document_class == "theory" and not self.has_exercise_signal(md_text):
            return []
        return [
            ExerciseUnit(
                source_pdf=str(pdf_path),
                document_class=document_class,
                title=pdf_path.stem,
                exercise_no="",
                statement_lines=[_compact_text(md_text)],
                solution_lines=[],
            )
        ]

    def _units_from_positions(
        self,
        pdf_path: Path,
        document_class: str,
        blocks: List[ExerciseBlock],
        starts: List[int],
    ) -> List[ExerciseUnit]:
        units: List[ExerciseUnit] = []
        for idx, start in enumerate(starts):
            end = starts[idx + 1] if idx + 1 < len(starts) else len(blocks)
            span = blocks[start:end]
            unit = self._unit_from_span(pdf_path, document_class, span)
            if unit is not None:
                units.append(unit)
        return units

    def _unit_from_span(
        self,
        pdf_path: Path,
        document_class: str,
        span: List[ExerciseBlock],
    ) -> Optional[ExerciseUnit]:
        if not span:
            return None
        first = span[0]
        title = first.heading or pdf_path.stem
        number = first.number
        statement_lines: List[str] = []
        solution_lines: List[str] = []
        in_solution = first.kind == "solution"

        if first.kind == "exercise":
            statement_lines.extend(first.lines)
        elif first.kind == "solution":
            solution_lines.extend(first.lines)
        else:
            statement_lines.extend(first.lines)

        for block in span[1:]:
            if block.kind == "solution":
                in_solution = True
                solution_lines.extend(block.lines)
                continue
            target = solution_lines if in_solution else statement_lines
            target.extend(block.lines)

        if not statement_lines and solution_lines:
            seed = _sentence_pool("\n".join(solution_lines), max_segments=3)
            statement_lines = seed[:1] if seed else [title]

        title = title or (f"Exercise {number}" if number else pdf_path.stem)
        return ExerciseUnit(
            source_pdf=str(pdf_path),
            document_class=document_class,
            title=title,
            exercise_no=number,
            statement_lines=statement_lines,
            solution_lines=solution_lines,
        )


class WorkedExampleExtractor:
    def __init__(self, theory_index: TheoryConceptIndex):
        self.theory_index = theory_index

    def extract(
        self,
        unit: ExerciseUnit,
        *,
        example_index: int,
        pdf_extractor: str,
    ) -> WorkedExampleRecord:
        statement_text = _compact_lines(unit.statement_lines)
        solution_text = _compact_lines(unit.solution_lines)
        example_type = "worked_example" if solution_text else "practice_item"
        combined_text = "\n\n".join(x for x in (statement_text, solution_text) if x)
        source_hint = Path(unit.source_pdf).stem
        language = _language_guess(combined_text)
        key_equations = _dedup_texts(
            [eq for eq in _extract_equations(combined_text, max_items=80) if _equation_is_publishable(eq)],
            max_items=12,
        )
        statement_equations = _dedup_texts(
            [eq for eq in _extract_equations(statement_text, max_items=32) if _equation_is_publishable(eq)],
            max_items=4,
        )
        statement_latex = statement_equations[0] if statement_equations else (key_equations[0] if key_equations else "")
        title = self._infer_title(unit, statement_text, solution_text)
        problem_type = self._infer_problem_type("\n".join([title, source_hint, statement_text, solution_text]))
        concept_refs = self.theory_index.link_text(
            "\n".join([title, statement_text, solution_text, " ".join(key_equations)]),
            source_hint=source_hint,
            limit=4,
        )
        prereq_refs = self.theory_index.prereqs_for(concept_refs, limit=6)
        solution_steps = self._extract_solution_steps(solution_text, key_equations)
        final_answer_text, final_answer_latex = self._infer_final_answer(solution_text, key_equations)
        givens = self._infer_givens(statement_text, statement_equations or key_equations)
        goal = self._infer_goal(title, statement_text)
        difficulty = self._infer_difficulty(problem_type, example_type, solution_steps, key_equations, statement_text)
        common_errors = COMMON_ERRORS_BY_TYPE.get(problem_type, COMMON_ERRORS_BY_TYPE["generic_math"])
        result_checks = RESULT_CHECKS_BY_TYPE.get(problem_type, RESULT_CHECKS_BY_TYPE["generic_math"])
        error_patterns = [_slugify(x, fallback="error") for x in common_errors]
        tags = _dedup_texts(
            [
                "example",
                "worked_solution" if example_type == "worked_example" else "practice_item",
                problem_type,
                unit.document_class,
                Path(unit.source_pdf).stem,
            ],
            max_items=12,
        )
        example_id = self._build_example_id(unit, problem_type, example_index)
        quality = {
            "statement_noise_score": _noise_score(statement_text),
            "solution_noise_score": _noise_score(solution_text),
            "key_equation_count": len(key_equations),
            "step_count": len(solution_steps),
            "concept_link_count": len(concept_refs),
        }
        return WorkedExampleRecord(
            example_id=example_id,
            title=title,
            source_pdf=unit.source_pdf,
            page_start=None,
            page_end=None,
            language=language,
            example_type=example_type,
            problem_type=problem_type,
            difficulty=difficulty,
            document_class=unit.document_class,
            statement_text=statement_text,
            statement_latex=statement_latex,
            givens=givens,
            goal=goal,
            concept_refs=concept_refs,
            prereq_refs=prereq_refs,
            key_equations=key_equations,
            solution_steps=solution_steps,
            final_answer_text=final_answer_text,
            final_answer_latex=final_answer_latex,
            result_checks=result_checks,
            common_errors=common_errors,
            error_patterns=error_patterns,
            tags=tags,
            quality=quality,
            pdf_extractor=pdf_extractor,
        )

    def _build_example_id(self, unit: ExerciseUnit, problem_type: str, example_index: int) -> str:
        stem = _slugify(Path(unit.source_pdf).stem, fallback="doc")
        num = _slugify(unit.exercise_no, fallback=str(example_index + 1))
        ptype = _slugify(problem_type, fallback="math")
        return f"ex_{stem}_{ptype}_{num}"

    def _infer_title(self, unit: ExerciseUnit, statement_text: str, solution_text: str) -> str:
        heading = _clean_ocr_artifacts(unit.title).strip()
        if heading and not heading.lower().startswith("corrige"):
            return heading[:160]
        text = statement_text or solution_text
        segs = _sentence_pool(text, max_segments=4)
        if segs:
            return segs[0][:160]
        if unit.exercise_no:
            return f"Exercise {unit.exercise_no}"
        return Path(unit.source_pdf).stem

    def _infer_problem_type(self, text: str) -> str:
        low = _fold_text(text).lower()
        ranked: List[Tuple[int, str]] = []
        for ptype, hints in PROBLEM_TYPE_HINTS.items():
            score = 0
            for hint in hints:
                if hint and hint in low:
                    score += 1
            if score:
                ranked.append((score, ptype))
        if not ranked:
            return "generic_math"
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return ranked[0][1]

    def _infer_goal(self, title: str, statement_text: str) -> str:
        for seg in _sentence_pool(statement_text or title, max_segments=6):
            if GOAL_RE.search(seg):
                return seg[:200]
        if title and GOAL_RE.search(title):
            return title[:200]
        return "Solve the exercise and justify the final result."

    def _infer_givens(self, statement_text: str, equations: Sequence[str]) -> List[str]:
        out: List[str] = []
        out.extend([str(x).strip() for x in list(equations or [])[:2] if str(x).strip()])
        for seg in _sentence_pool(statement_text, max_segments=8):
            if GIVEN_RE.search(seg) or not out:
                out.append(seg[:180])
            if len(out) >= 4:
                break
        return _dedup_texts(out, max_items=4)

    def _extract_solution_steps(self, solution_text: str, equations: Sequence[str]) -> List[WorkedExampleStep]:
        if not solution_text:
            return []
        lines = [ln.strip() for ln in solution_text.splitlines() if ln.strip()]
        chunks: List[str] = []
        current: List[str] = []

        for line in lines:
            if ENUM_STEP_RE.match(line) or FINAL_ANSWER_RE.search(line):
                if current:
                    chunks.append(" ".join(current).strip())
                    current = []
                current.append(line)
            elif len(line) <= 220:
                current.append(line)
            else:
                if current:
                    chunks.append(" ".join(current).strip())
                    current = []
                chunks.append(line.strip())
        if current:
            chunks.append(" ".join(current).strip())

        if len(chunks) < 2:
            chunks = _sentence_pool(solution_text, max_segments=8)

        eq_pool = list(equations or [])
        steps: List[WorkedExampleStep] = []
        for idx, chunk in enumerate(_dedup_texts(chunks, max_items=8), start=1):
            action = self._infer_step_action(chunk)
            step_eq = ""
            for eq in eq_pool:
                if eq in chunk:
                    step_eq = eq
                    break
            if not step_eq:
                local_eqs = [eq for eq in _extract_equations(chunk, max_items=6) if _equation_is_publishable(eq)]
                step_eq = local_eqs[0] if local_eqs else ""
            why = self._infer_step_why(chunk)
            steps.append(
                WorkedExampleStep(
                    step_no=idx,
                    action=action,
                    text=chunk[:300],
                    latex=step_eq,
                    why=why[:200],
                )
            )
        return steps

    def _infer_step_action(self, text: str) -> str:
        low = _fold_text(text).lower()
        if "decompose" in low or "elements simples" in low:
            return "decompose"
        if "substit" in low or "rempla" in low:
            return "substitute"
        if "derive" in low or "deriv" in low:
            return "differentiate"
        if "integr" in low:
            return "integrate"
        if "applique" in low or "apply" in low or "utilis" in low:
            return "apply_rule"
        if "compare" in low:
            return "compare"
        if "conclu" in low or "donc" in low or "ainsi" in low:
            return "conclude"
        if "simplif" in low:
            return "simplify"
        return "transform"

    def _infer_step_why(self, text: str) -> str:
        low = _fold_text(text).lower()
        for marker in ("parce que", "puisque", "car", "afin de", "to", "because", "since"):
            pos = low.find(marker)
            if pos >= 0:
                return text[pos:].strip()
        if FINAL_ANSWER_RE.search(text):
            return "This step consolidates the final result."
        return ""

    def _infer_final_answer(self, solution_text: str, equations: Sequence[str]) -> Tuple[str, str]:
        lines = [ln.strip() for ln in solution_text.splitlines() if ln.strip()]
        for line in reversed(lines[-12:]):
            if FINAL_ANSWER_RE.search(line):
                eqs = [eq for eq in _extract_equations(line, max_items=4) if _equation_is_publishable(eq)]
                return line[:220], (eqs[0] if eqs else "")
        if equations:
            eq = list(equations)[-1]
            return f"Final result: {eq}", eq
        segs = _sentence_pool(solution_text, max_segments=6)
        if segs:
            return segs[-1][:220], ""
        return "", ""

    def _infer_difficulty(
        self,
        problem_type: str,
        example_type: str,
        steps: Sequence[WorkedExampleStep],
        equations: Sequence[str],
        statement_text: str,
    ) -> str:
        score = 0
        score += min(4, len(list(steps or [])))
        score += min(3, len(list(equations or [])) // 2)
        score += 1 if example_type == "worked_example" else 0
        score += 1 if len(statement_text) > 500 else 0
        if problem_type in {"inverse_laplace", "power_series_expansion", "differential_equation"}:
            score += 1
        if score <= 2:
            return "easy"
        if score <= 5:
            return "medium"
        return "hard"


class WorkedExampleQualityGate:
    def __init__(self, *, min_statement_chars: int = 32):
        self.min_statement_chars = max(16, int(min_statement_chars))

    def validate(self, rec: WorkedExampleRecord) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if len(rec.statement_text.strip()) < self.min_statement_chars:
            reasons.append(f"statement_too_short:{len(rec.statement_text.strip())}")
        if rec.example_type == "worked_example" and not rec.solution_steps:
            reasons.append("missing_solution_steps")
        if rec.example_type == "worked_example" and not (rec.final_answer_text or rec.final_answer_latex or rec.key_equations):
            reasons.append("missing_final_answer")
        if rec.quality.get("statement_noise_score", 0.0) > 0.8:
            reasons.append("statement_noise_too_high")
        if rec.example_type == "worked_example" and rec.quality.get("solution_noise_score", 0.0) > 1.0:
            reasons.append("solution_noise_too_high")
        if not rec.concept_refs and not rec.key_equations and rec.problem_type == "generic_math":
            reasons.append("ungrounded_example")
        return (not reasons), reasons


class WorkedExamplePackWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.index_dir = out_dir / "indexes"

    def write(
        self,
        *,
        examples: Sequence[WorkedExampleRecord],
        doc_stats: Sequence[Dict[str, Any]],
        theory_pack_ref: str,
        inputs: Sequence[str],
    ) -> Dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        example_rows = [rec.to_json() for rec in examples]
        sources_rows = self._build_sources(examples)
        concept_to_examples = self._index_examples(examples, "concept_refs")
        problem_type_to_examples = self._index_scalar(examples, "problem_type")
        difficulty_to_examples = self._index_scalar(examples, "difficulty")
        error_pattern_to_examples = self._index_examples(examples, "error_patterns")

        _write_jsonl(self.out_dir / "examples.jsonl", example_rows)
        _write_jsonl(self.out_dir / "sources.jsonl", sources_rows)
        _write_json(self.index_dir / "concept_to_examples.json", concept_to_examples)
        _write_json(self.index_dir / "problem_type_to_examples.json", problem_type_to_examples)
        _write_json(self.index_dir / "difficulty_to_examples.json", difficulty_to_examples)
        _write_json(self.index_dir / "error_pattern_to_examples.json", error_pattern_to_examples)

        manifest = {
            "schema": "worked_example_pack/v1",
            "created_at": now_iso(),
            "theory_pack_ref": os.path.abspath(str(theory_pack_ref or "")),
            "inputs": [os.path.abspath(str(x)) for x in inputs],
            "example_count": len(example_rows),
            "source_count": len(sources_rows),
            "by_example_type": dict(Counter(str(rec.example_type) for rec in examples)),
            "by_problem_type": dict(Counter(str(rec.problem_type) for rec in examples)),
            "by_document_class": dict(Counter(str(rec.document_class) for rec in examples)),
            "by_pdf_extractor": dict(Counter(str(rec.pdf_extractor) for rec in examples)),
            "artifacts": {
                "examples": "examples.jsonl",
                "sources": "sources.jsonl",
                "concept_to_examples": "indexes/concept_to_examples.json",
                "problem_type_to_examples": "indexes/problem_type_to_examples.json",
                "difficulty_to_examples": "indexes/difficulty_to_examples.json",
                "error_pattern_to_examples": "indexes/error_pattern_to_examples.json",
            },
            "documents": list(doc_stats),
        }
        _write_json(self.out_dir / "manifest.json", manifest)
        return manifest

    def _build_sources(self, examples: Sequence[WorkedExampleRecord]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for rec in examples:
            rows.append(
                {
                    "source_id": f"{rec.example_id}_statement",
                    "example_id": rec.example_id,
                    "source_pdf": rec.source_pdf,
                    "page_start": rec.page_start,
                    "page_end": rec.page_end,
                    "snippet_text": rec.statement_text[:1200],
                    "snippet_latex": rec.statement_latex,
                    "role": "statement",
                }
            )
            for step in rec.solution_steps[:8]:
                rows.append(
                    {
                        "source_id": f"{rec.example_id}_step_{step.step_no}",
                        "example_id": rec.example_id,
                        "source_pdf": rec.source_pdf,
                        "page_start": rec.page_start,
                        "page_end": rec.page_end,
                        "snippet_text": step.text,
                        "snippet_latex": step.latex,
                        "role": "solution_step",
                    }
                )
        return rows

    def _index_examples(self, examples: Sequence[WorkedExampleRecord], field_name: str) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for rec in examples:
            values = getattr(rec, field_name)
            for value in values:
                key = str(value or "").strip()
                if key and rec.example_id not in out[key]:
                    out[key].append(rec.example_id)
        return {k: v for k, v in sorted(out.items(), key=lambda x: x[0].lower())}

    def _index_scalar(self, examples: Sequence[WorkedExampleRecord], field_name: str) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for rec in examples:
            key = str(getattr(rec, field_name) or "").strip()
            if key:
                out[key].append(rec.example_id)
        return {k: v for k, v in sorted(out.items(), key=lambda x: x[0].lower())}


class WorkedExamplePipeline:
    def __init__(
        self,
        *,
        theory_pack: str,
        out_dir: str,
        pdf_extractor: str = "auto",
        kgocr_index: str = "",
        min_statement_chars: int = 32,
        max_examples_per_doc: int = 64,
    ):
        self.theory_pack = os.path.abspath(str(theory_pack or ""))
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.pdf_extractor = str(pdf_extractor or "auto")
        self.kgocr_index_path = str(kgocr_index or "").strip()
        self.min_statement_chars = max(16, int(min_statement_chars))
        self.max_examples_per_doc = max(1, int(max_examples_per_doc))

        self.theory_index = TheoryConceptIndex(self.theory_pack)
        self.classifier = ExerciseDocumentClassifier()
        self.segmenter = ExerciseSegmenter()
        self.extractor = WorkedExampleExtractor(self.theory_index)
        self.quality_gate = WorkedExampleQualityGate(min_statement_chars=self.min_statement_chars)
        self.writer = WorkedExamplePackWriter(self.out_dir)

    def run(self, inputs: Sequence[str]) -> int:
        in_paths = [Path(x).expanduser().resolve() for x in inputs]
        kgocr_index: Optional[Dict[str, Any]] = None
        if self.kgocr_index_path:
            kgocr_index, kgocr_error = _load_kgocr_index(Path(self.kgocr_index_path))
            if kgocr_index is None:
                print(f"[worked_examples] invalid_kgocr_index:{kgocr_error}")
                return 2
            print(f"[worked_examples] using kgocr index: {kgocr_index.get('path')}")
        else:
            ready, reason = _pdf_extractor_ready(self.pdf_extractor)
            if not ready:
                print(f"[worked_examples] extractor_unavailable:{reason}")
                print("[worked_examples] install/fix marker or pymupdf4llm before running this pipeline")
                return 2
        pdfs = _find_pdfs(in_paths)
        if not pdfs:
            print("[worked_examples] no PDF files found in --input paths")
            return 2
        if not self.theory_index.concepts:
            print("[worked_examples] warning: theory pack missing or empty; concept linking will be weak")

        accepted: List[WorkedExampleRecord] = []
        doc_stats: List[Dict[str, Any]] = []
        artifact_dir = self.out_dir / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)

        for pdf in pdfs:
            if kgocr_index is not None:
                md_text, extractor_used, kgocr_error = _read_markdown_from_kgocr(pdf, kgocr_index)
                if kgocr_error:
                    doc_stats.append(
                        {
                            "source_pdf": str(pdf),
                            "ok": False,
                            "error": f"kgocr:{kgocr_error}",
                            "pdf_extractor": "kgocr",
                            "kgocr_index": str(kgocr_index.get("path") or ""),
                        }
                    )
                    print(f"[worked_examples] failed: {pdf.name} (kgocr:{kgocr_error})")
                    continue
            else:
                md_text, extractor_used = _read_pdf_to_markdown(pdf, extractor_mode=self.pdf_extractor)
            if not md_text:
                doc_stats.append(
                    {
                        "source_pdf": str(pdf),
                        "ok": False,
                        "error": "failed_to_extract_text",
                        "pdf_extractor": self.pdf_extractor,
                    }
                )
                print(f"[worked_examples] failed: {pdf.name} (failed_to_extract_text)")
                continue

            doc_md = artifact_dir / f"{pdf.stem}.md"
            doc_md.write_text(md_text, encoding="utf-8")
            document_class = self.classifier.classify(pdf, md_text)
            units = self.segmenter.segment(pdf, md_text, document_class)
            accepted_doc = 0
            rejected_doc = 0
            rejected_examples: List[Dict[str, Any]] = []

            for unit_idx, unit in enumerate(units[: self.max_examples_per_doc], start=1):
                rec = self.extractor.extract(
                    unit,
                    example_index=len(accepted) + unit_idx,
                    pdf_extractor=extractor_used or self.pdf_extractor,
                )
                ok, reasons = self.quality_gate.validate(rec)
                rec.quality["accepted"] = bool(ok)
                rec.quality["reasons"] = list(reasons)
                if ok:
                    accepted.append(rec)
                    accepted_doc += 1
                else:
                    rejected_doc += 1
                    rejected_examples.append(
                        {
                            "example_id": rec.example_id,
                            "title": rec.title,
                            "reasons": list(reasons),
                        }
                    )

            doc_stats.append(
                {
                    "source_pdf": str(pdf),
                    "ok": True,
                    "pdf_extractor": extractor_used or self.pdf_extractor,
                    "document_class": document_class,
                    "artifact_markdown": str(doc_md),
                    "units_seen": len(units),
                    "examples_ok": accepted_doc,
                    "examples_rejected": rejected_doc,
                    "rejected_examples": rejected_examples[:12],
                }
            )
            print(
                f"[worked_examples] ok: {pdf.name} "
                f"(class={document_class} units={len(units)} examples={accepted_doc} "
                f"rejected={rejected_doc} extractor={extractor_used or self.pdf_extractor})"
            )

        manifest = self.writer.write(
            examples=accepted,
            doc_stats=doc_stats,
            theory_pack_ref=self.theory_pack,
            inputs=[str(x) for x in in_paths],
        )
        print(f"[worked_examples] wrote: {self.out_dir / 'manifest.json'}")
        print(f"[worked_examples] wrote: {self.out_dir / 'examples.jsonl'}")
        print(f"[worked_examples] wrote: {self.out_dir / 'sources.jsonl'}")
        if not accepted:
            print("[worked_examples] no examples passed quality gate")
            return 1
        print(
            f"[worked_examples] summary: examples={manifest.get('example_count')} "
            f"problem_types={len(list((manifest.get('by_problem_type') or {}).keys()))}"
        )
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build a WorkedExamplePack from math-heavy exercise sheets and corriges."
    )
    ap.add_argument("--input", nargs="+", required=True, help="One or more PDF files or directories.")
    ap.add_argument("--out", required=True, help="Output folder for the WorkedExamplePack.")
    ap.add_argument(
        "--theory-pack",
        required=True,
        help="Path to tutor_ready.json or a theory-pack directory containing tutor_ready.json.",
    )
    ap.add_argument(
        "--pdf-extractor",
        choices=["auto", "marker", "pymupdf4llm"],
        default=os.environ.get("WEX_PDF_EXTRACTOR", "auto"),
        help="PDF extraction backend to use (default: auto).",
    )
    ap.add_argument(
        "--kgocr-index",
        default=os.environ.get("WEX_KGOCR_INDEX", ""),
        help="Optional path to kgocr_index.json. When set, kg3 uses only kgocr OCR-vetted markdown.",
    )
    ap.add_argument(
        "--min-statement-chars",
        type=int,
        default=32,
        help="Minimum statement length required to keep an example.",
    )
    ap.add_argument(
        "--max-examples-per-doc",
        type=int,
        default=64,
        help="Maximum extracted units to evaluate per document.",
    )
    args = ap.parse_args()

    pipe = WorkedExamplePipeline(
        theory_pack=str(args.theory_pack),
        out_dir=str(args.out),
        pdf_extractor=str(args.pdf_extractor),
        kgocr_index=str(args.kgocr_index),
        min_statement_chars=int(args.min_statement_chars),
        max_examples_per_doc=int(args.max_examples_per_doc),
    )
    return pipe.run(args.input)


if __name__ == "__main__":
    raise SystemExit(main())
