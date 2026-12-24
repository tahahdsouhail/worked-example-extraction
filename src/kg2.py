#!/usr/bin/env python3
"""
kg2.py

Pre-Zeus ingestion and curriculum curation pipeline.
- Reads PDF files
- Converts to Markdown and LaTeX artifacts
- Uses a separate LLM (KG2_LLM_*) to extract/rank core concepts + equations
- Saves ranked concept plan for tutoring order

This script is intentionally independent from Zeus runtime policies.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests  # type: ignore
except Exception:
    requests = None  # type: ignore

try:
    import pymupdf4llm  # type: ignore
except Exception:
    pymupdf4llm = None  # type: ignore

try:
    from marker.converters.pdf import PdfConverter as MarkerPdfConverter  # type: ignore
    from marker.models import create_model_dict as marker_create_model_dict  # type: ignore
    from marker.output import text_from_rendered as marker_text_from_rendered  # type: ignore
except Exception:
    MarkerPdfConverter = None  # type: ignore
    marker_create_model_dict = None  # type: ignore
    marker_text_from_rendered = None  # type: ignore


ALLOWED_BLOOM = {"remember", "understand", "apply", "analyze", "evaluate", "create"}
BLOOM_ORDER = {
    "remember": 0,
    "understand": 1,
    "apply": 2,
    "analyze": 3,
    "evaluate": 4,
    "create": 5,
}
KG2_FORCED_LLM_MODE = "openai_compat"
KG2_FORCED_LLM_BASE_URL = "http://localhost:11434"
KG2_FORCED_LLM_MODEL = "qwen3:8b"

KG2_JSON_SYSTEM_PROMPT = (
    "You are a strict JSON API for curriculum extraction. "
    "Return exactly one valid JSON object and nothing else. "
    "Do not output prose, markdown, code fences, comments, or analysis. "
    "If uncertain, still return the requested schema with empty arrays."
)

LATIN_LETTER_CLASS = "A-Za-zÀ-ÖØ-öø-ÿŒœÆæ"
LATIN_LOWER_CLASS = "a-zà-öø-ÿœæ"
LATIN_ALPHA_RE = rf"[{LATIN_LETTER_CLASS}]"
LATIN_WORD_RE = rf"[{LATIN_LETTER_CLASS}]{{2,}}"
LATIN_TOKEN_RE = rf"[{LATIN_LETTER_CLASS}][{LATIN_LETTER_CLASS}0-9\-]*"
LATIN_TOKEN_UNDERSCORE_RE = rf"[{LATIN_LETTER_CLASS}][{LATIN_LETTER_CLASS}0-9_]*"
TOC_HEADINGS_FOLDED = {"contents", "sommaire", "table of contents", "table des matieres"}
REFERENCE_HEADINGS_FOLDED = {"bibliography", "bibliographie", "references", "works cited"}

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "over",
    "under",
    "have",
    "has",
    "had",
    "will",
    "shall",
    "would",
    "could",
    "should",
    "where",
    "when",
    "what",
    "which",
    "whose",
    "about",
    "through",
    "between",
    "there",
    "their",
    "them",
    "also",
    "such",
    "using",
    "used",
    "use",
    "can",
    "may",
    "might",
    "are",
    "was",
    "were",
    "been",
    "being",
    "your",
    "ours",
    "our",
    "you",
    "its",
    "they",
    "these",
    "those",
}


_MARKER_ARTIFACT_DICT: Optional[Dict[str, Any]] = None


def _kg2_log(message: str) -> None:
    print(str(message), flush=True)


def _fmt_seconds(seconds: float) -> str:
    try:
        value = float(seconds)
    except Exception:
        value = 0.0
    return f"{max(0.0, value):.1f}s"


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except Exception:
        return int(default)


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except Exception:
        return float(default)


def _fold_text(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _find_latin_tokens(text: str, *, allow_underscore: bool = False) -> List[str]:
    pattern = LATIN_TOKEN_UNDERSCORE_RE if allow_underscore else LATIN_TOKEN_RE
    return re.findall(pattern, str(text or ""))


def _repair_mojibake_math(text: str) -> str:
    """
    Repair common UTF-8->CP1252 mojibake sequences seen in extracted equations.
    Run this before and after punctuation normalization so partially-normalized
    sequences are still repaired.
    """
    out = str(text or "")
    replacements = (
        ("\u00e2\u02c6\u2018", "\u03a3"),
        ("\u00e2\u02c6'", "\u03a3"),
        ("\u00e2\u02c6\u0161", "\u221a"),
        ("\u00cf\u20ac", "\u03c0"),
        ("\u00e2\u02c6\u2014", "*"),
        ("\u00e2\u02c6-", "*"),
    )
    for bad, good in replacements:
        out = out.replace(bad, good)
    return out


def _normalize_unicode_text(text: str) -> str:
    out = str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    out = _repair_mojibake_math(out)
    out = out.translate(UNICODE_PUNCT_TRANSLATIONS)
    out = _repair_mojibake_math(out)
    out = out.replace("\u2060", "")
    return out


def _repair_linewrap_ocr(text: str) -> str:
    out = _normalize_unicode_text(text)
    out = re.sub(rf"({LATIN_WORD_RE})\s*-\s*\n\s*({LATIN_WORD_RE})", r"\1\2", out)
    suffix_alt = "|".join(sorted({re.escape(x) for x in SPLIT_TOKEN_SUFFIXES}, key=len, reverse=True))
    out = re.sub(
        rf"\b([{LATIN_LETTER_CLASS}]{{3,12}})\s+(?=({suffix_alt})\b)([{LATIN_LETTER_CLASS}]{{2,16}})\b",
        lambda m: f"{m.group(1)}{m.group(2)}",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(rf"(?<=[{LATIN_LETTER_CLASS}0-9,;:])\n(?=[{LATIN_LOWER_CLASS}][{LATIN_LOWER_CLASS}\-]{{1,}})", " ", out)
    return out


def _strip_inline_citation_fragments(text: str) -> str:
    out = str(text or "")
    out = re.sub(r"\s*\[(?:\d+\s*(?:[-,]\s*\d+)*)\](?=(?:[\s,;:.])|$)", "", out)
    out = re.sub(
        r"\s*\((?:[A-Z][A-Za-z'`\-]+(?:\s+et al\.)?(?:,\s*(?:19|20)\d{2}[a-z]?)"
        r"(?:;\s*[A-Z][A-Za-z'`\-]+(?:\s+et al\.)?(?:,\s*(?:19|20)\d{2}[a-z]?))*)\)(?=(?:[\s,;:.])|$)",
        "",
        out,
    )
    out = re.sub(r"\b(?:doi|arxiv)\s*:\s*\S+\b", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip()


def _page_header_footer_key(line: str) -> str:
    clean = _fold_text(_normalize_unicode_text(line))
    clean = re.sub(r"^\s{0,3}#{1,4}\s+", "", clean)
    clean = re.sub(r"\bpages?\b", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\b\d+\b", "", clean)
    clean = re.sub(r"[^A-Za-z]+", " ", clean).strip().lower()
    if len(clean) < 6:
        return ""
    tokens = clean.split()
    if len(tokens) > 10:
        return ""
    return " ".join(tokens)


def _looks_like_page_marker(line: str) -> bool:
    clean = _normalize_unicode_text(line).strip()
    if not clean:
        return False
    if re.fullmatch(r"(?:page\s+)?\d{1,4}(?:\s*/\s*\d{1,4})?", clean, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"[ivxlcdm]{1,8}", clean, flags=re.IGNORECASE):
        return True
    return False


def _looks_like_toc_line(line: str) -> bool:
    clean = _fold_text(_normalize_unicode_text(line)).strip()
    if not clean:
        return False
    if re.search(r"\.{3,}\s*\d{1,4}\s*$", clean):
        return True
    if re.search(r"(?:\.{2,}|_{2,})\s*\d{1,4}\s*$", clean):
        return True
    if re.fullmatch(r"(?:\d+(?:\.\d+)*)?\s*[A-Za-z][A-Za-z0-9 ,:/\-]{4,}\s+\d{1,4}", clean):
        return True
    return False


def _looks_like_reference_line(line: str) -> bool:
    clean = _fold_text(_normalize_unicode_text(line)).strip()
    if not clean:
        return False
    if re.match(r"^\[\d{1,3}\]\s+", clean):
        return True
    if re.match(r"^\d{1,3}\.\s+[A-Z][A-Za-z'`\-]+", clean):
        return True
    if re.search(r"\b(?:doi|arxiv|proc\.|proceedings|journal|vol\.|no\.|pp\.)\b", clean, flags=re.IGNORECASE):
        return True
    if re.search(r"\b(?:19|20)\d{2}\b", clean) and re.search(r"[A-Z][A-Za-z'`\-]+,\s*(?:[A-Z]\.)", clean):
        return True
    return False


def _clean_document_lines(text: str) -> List[str]:
    repaired = _repair_linewrap_ocr(text)
    raw_lines = [str(line or "") for line in repaired.splitlines()]
    repeated = {
        key
        for key, count in Counter(_page_header_footer_key(line) for line in raw_lines).items()
        if key and count >= 3
    }

    cleaned: List[str] = []
    in_toc = False
    in_refs = False
    toc_nonmatches = 0
    for raw in raw_lines:
        line = _normalize_unicode_text(raw).strip()
        if not line:
            if not in_refs:
                cleaned.append("")
            if in_toc:
                toc_nonmatches = 0
            continue

        heading_match = re.match(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$", line)
        heading_text = str(heading_match.group(2) or "").strip() if heading_match else ""
        heading_folded = _fold_text(heading_text).strip().lower() if heading_match else ""
        if heading_match and heading_folded in TOC_HEADINGS_FOLDED:
            in_toc = True
            toc_nonmatches = 0
            continue
        if heading_match and heading_folded in REFERENCE_HEADINGS_FOLDED:
            in_refs = True
            continue
        if in_refs:
            if heading_match and heading_folded not in REFERENCE_HEADINGS_FOLDED:
                in_refs = False
            else:
                continue

        if in_toc:
            if _looks_like_toc_line(line) or _looks_like_page_marker(line):
                toc_nonmatches = 0
                continue
            toc_nonmatches += 1
            if toc_nonmatches <= 1:
                continue
            in_toc = False

        if _looks_like_page_marker(line):
            continue
        if _looks_like_toc_line(line):
            continue
        if _looks_like_reference_line(line):
            continue

        key = _page_header_footer_key(line)
        if key and key in repeated and len(line) <= 120 and not line.endswith((".", "?", "!", ":")):
            continue

        line = _strip_inline_citation_fragments(line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        cleaned.append(line)
    return cleaned


def _norm_text(text: str) -> str:
    out = "\n".join(_clean_document_lines(text))
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _fold_text(str(text or "")).lower()).strip()


NOISE_CONCEPT_KEYS = {
    "cid",
    "fig",
    "figure",
    "ieee",
    "vol",
    "etal",
    "lemma",
    "theorem",
    "proof",
    "www",
    "http",
}

PROCEDURAL_CONCEPT_VERBS = {
    "accept",
    "choose",
    "compute",
    "decide",
    "determine",
    "draw",
    "evaluate",
    "find",
    "initialize",
    "initialise",
    "loop",
    "make",
    "run",
    "sample",
    "set",
    "solve",
    "take",
    "update",
    "use",
}

GENERIC_WHY_MARKERS = (
    "heuristic foundational ordering",
    "equation-grounded retrieval checks",
    "equation-grounded checkpoints",
    "foundational concept for this document",
    "foundational concept for this curriculum",
    "llm-ranked",
)

MOJIBAKE_MARKERS = (
    "\u00e2\u20ac",
    "\u00ef\u00ac",
    "\u00c3",
    "\ufffd",
)

UNICODE_PUNCT_TRANSLATIONS = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u200b": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u2212": "-",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }
)

SPLIT_TOKEN_SUFFIXES = (
    "ability",
    "abilities",
    "ality",
    "ance",
    "ances",
    "ation",
    "ations",
    "ative",
    "atives",
    "atory",
    "ence",
    "ences",
    "ential",
    "entials",
    "hood",
    "ically",
    "ility",
    "ilities",
    "iness",
    "ing",
    "ings",
    "isation",
    "isations",
    "ization",
    "izations",
    "izer",
    "izers",
    "ment",
    "ments",
    "ness",
    "ology",
    "ologies",
    "orithm",
    "orithms",
    "sion",
    "sions",
    "tion",
    "tions",
    "tive",
    "tives",
    "ure",
    "ures",
)

LEADING_FILLER_WORDS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "its",
    "their",
    "our",
    "such",
}

TRAILING_FILLER_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "for",
    "with",
    "via",
    "in",
    "on",
    "to",
    "from",
    "by",
}

FRAGMENT_STARTERS = {
    "as",
    "by",
    "for",
    "from",
    "if",
    "in",
    "of",
    "on",
    "than",
    "that",
    "to",
    "via",
    "when",
    "where",
    "which",
    "while",
    "whose",
    "with",
}

GENERIC_META_HEADWORDS = {
    "application",
    "case",
    "definition",
    "discussion",
    "duration",
    "example",
    "examples",
    "extreme",
    "extremes",
    "issue",
    "part",
    "problem",
    "proof",
    "question",
    "unit",
    "version",
    "volume",
}

QUALIFIER_WORDS = {
    "basic",
    "converse",
    "final",
    "first",
    "further",
    "general",
    "introductory",
    "last",
    "main",
    "rigorous",
    "second",
    "simple",
    "third",
}

CAPTION_OR_FRONTMATTER_MARKERS = (
    "buy this book",
    "cambridge university press",
    "copyright",
    "on-screen viewing",
)

OCR_DEBRIS_TOKEN_PATTERNS = (
    r"\bgure\b",
    r"\binnite\b",
    r"\bparitycheck\b",
    r"\brst\b",
    r"\btness\b",
    r"\bdenition\b",
)

CONCEPT_CUE_VERBS = {
    "are",
    "captures",
    "defines",
    "denotes",
    "describes",
    "estimates",
    "gives",
    "is",
    "maps",
    "means",
    "models",
    "optimizes",
    "optimises",
    "provides",
    "refers",
    "uses",
    "was",
    "were",
    "yields",
}

PROCEDURAL_CONTEXT_STARTERS = {
    "algorithm",
    "assign",
    "choose",
    "compute",
    "decide",
    "draw",
    "else",
    "elseif",
    "elsif",
    "find",
    "for",
    "given",
    "if",
    "initialize",
    "initialise",
    "input",
    "let",
    "loop",
    "output",
    "repeat",
    "return",
    "sample",
    "set",
    "step",
    "take",
    "update",
    "until",
    "while",
}

PROCEDURAL_CONTEXT_PATTERNS = (
    r"\bfor each\b",
    r"\brepeat until\b",
    r"\bsubject to\b",
    r"\bpseudo-?code\b",
    r"\bprocedure\b",
    r"\balgorithm\s+\d+\b",
    r"\bstep\s+\d+\b",
    r"\bupdate rule\b",
    r"\bgradient descent\b.*\b(iteration|step|update)\b",
    r"\b(arg\s*min|arg\s*max)\b.*\b(step|update|iterate|loop)\b",
)

PHRASE_CONNECTORS = {"and", "for", "in", "of", "on", "over", "under", "via", "with"}

TECHNICAL_HEADWORDS = {
    "algorithm",
    "analysis",
    "approximation",
    "channel",
    "classifier",
    "controller",
    "covariance",
    "distribution",
    "dynamics",
    "energy",
    "entropy",
    "equation",
    "estimator",
    "filter",
    "function",
    "gradient",
    "graph",
    "hamiltonian",
    "hessian",
    "hypothesis",
    "information",
    "kernel",
    "likelihood",
    "loss",
    "mapping",
    "matrix",
    "measure",
    "method",
    "model",
    "objective",
    "operator",
    "optimization",
    "optimisation",
    "policy",
    "posterior",
    "prior",
    "probability",
    "process",
    "regression",
    "representation",
    "sampling",
    "signal",
    "state",
    "system",
    "theorem",
    "trace",
    "trajectory",
    "transform",
    "uncertainty",
    "variance",
    "vector",
}

CONCEPT_HEADWORD_TYPES = (
    "algorithm",
    "analysis",
    "channel",
    "classifier",
    "controller",
    "distribution",
    "dynamics",
    "entropy",
    "equation",
    "estimator",
    "function",
    "gradient",
    "graph",
    "hamiltonian",
    "hessian",
    "kernel",
    "likelihood",
    "loss",
    "mapping",
    "matrix",
    "method",
    "model",
    "objective",
    "operator",
    "policy",
    "posterior",
    "prior",
    "probability",
    "process",
    "proposition",
    "regression",
    "representation",
    "sampling",
    "signal",
    "state",
    "system",
    "theorem",
    "transform",
    "uncertainty",
    "variance",
    "vector",
)

NOUNISH_SUFFIXES = (
    "age",
    "ance",
    "ence",
    "ics",
    "ing",
    "ion",
    "ism",
    "ity",
    "ment",
    "ness",
    "ory",
    "ship",
    "sion",
    "ure",
)

STOPWORDS.update(
    {
        "a",
        "an",
        "au",
        "aux",
        "ce",
        "ces",
        "cet",
        "cette",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "elles",
        "en",
        "est",
        "et",
        "etre",
        "ete",
        "il",
        "ils",
        "la",
        "le",
        "les",
        "leur",
        "leurs",
        "mais",
        "notre",
        "nos",
        "ou",
        "par",
        "pas",
        "pour",
        "que",
        "qui",
        "sa",
        "se",
        "ses",
        "son",
        "sont",
        "sur",
        "une",
        "un",
        "vers",
        "vos",
        "votre",
    }
)
PROCEDURAL_CONCEPT_VERBS.update({"calculer", "choisir", "determiner", "mettre", "prendre", "resoudre", "trouver", "utiliser"})
GENERIC_WHY_MARKERS = GENERIC_WHY_MARKERS + (
    "classement heuristique",
    "concept fondamental de ce document",
    "concept fondamental de ce curriculum",
)
LEADING_FILLER_WORDS.update({"ce", "cet", "cette", "ces", "la", "le", "les", "un", "une"})
TRAILING_FILLER_WORDS.update({"de", "des", "du", "et", "en", "par", "pour", "sur"})
FRAGMENT_STARTERS.update({"comme", "dans", "de", "des", "du", "en", "lorsque", "ou", "pour", "quand", "que", "qui", "sans", "si", "sur", "vers", "avec"})
GENERIC_META_HEADWORDS.update({"definition", "discussion", "exemple", "partie", "preuve", "probleme", "question"})
QUALIFIER_WORDS.update({"deuxieme", "general", "premier", "premiere", "principal", "simple"})
CONCEPT_CUE_VERBS.update(
    {
        "correspond",
        "correspondent",
        "definit",
        "decrit",
        "designe",
        "est",
        "modelise",
        "represente",
        "signifie",
        "sont",
    }
)
PROCEDURAL_CONTEXT_STARTERS.update(
    {
        "algorithme",
        "calculer",
        "choisir",
        "determiner",
        "entree",
        "etape",
        "mettre",
        "pour",
        "repeter",
        "retourner",
        "si",
        "sinon",
        "sortie",
        "tant",
        "trouver",
        "utiliser",
    }
)
PROCEDURAL_CONTEXT_PATTERNS = PROCEDURAL_CONTEXT_PATTERNS + (
    r"\bpour chaque\b",
    r"\brepeter jusqu(?:'|’)a\b",
    r"\bsous contrainte\b",
    r"\bprocedure\b",
    r"\balgorithme\s+\d+\b",
    r"\betape\s+\d+\b",
)
PHRASE_CONNECTORS.update({"avec", "dans", "de", "des", "du", "en", "et", "par", "pour", "sans", "sur"})
TECHNICAL_HEADWORDS.update(
    {
        "algorithme",
        "analyse",
        "canal",
        "covariance",
        "distribution",
        "dynamique",
        "energie",
        "entropie",
        "equation",
        "estimateur",
        "etat",
        "filtre",
        "fonction",
        "gradient",
        "graphe",
        "hessien",
        "hypothese",
        "information",
        "methode",
        "modele",
        "noyau",
        "objectif",
        "operateur",
        "perte",
        "probabilite",
        "processus",
        "regression",
        "representation",
        "signal",
        "systeme",
        "theoreme",
        "variance",
        "vecteur",
        "vraisemblance",
    }
)
CONCEPT_HEADWORD_TYPES = CONCEPT_HEADWORD_TYPES + (
    "algorithme",
    "analyse",
    "canal",
    "distribution",
    "dynamique",
    "entropie",
    "equation",
    "etat",
    "filtre",
    "fonction",
    "gradient",
    "graphe",
    "methode",
    "modele",
    "noyau",
    "operateur",
    "processus",
    "regression",
    "representation",
    "signal",
    "systeme",
    "theoreme",
    "variance",
    "vecteur",
)
NOUNISH_SUFFIXES = NOUNISH_SUFFIXES + ("ateur", "eur", "ique", "isme", "ite", "teur", "tion")
FRENCH_HINT_TOKENS = {
    "avec",
    "dans",
    "des",
    "donc",
    "est",
    "la",
    "le",
    "les",
    "pour",
    "qui",
    "sur",
    "une",
    "un",
}
ENGLISH_HINT_TOKENS = {"and", "for", "from", "that", "the", "these", "this", "those", "with"}


def _clean_ocr_artifacts(text: str) -> str:
    t = _normalize_unicode_text(text)
    t = re.sub(r"\(cid:\d+\)", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\bcid:\d+\b", "", t, flags=re.IGNORECASE)
    t = _strip_inline_citation_fragments(t)
    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return t


def _has_unmatched_punctuation(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: List[str] = []
    for ch in str(text or ""):
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return True
            stack.pop()
    return bool(stack)


def _has_ocr_debris(text: str) -> bool:
    raw = str(text or "")
    low = raw.lower()
    if not raw:
        return False
    if "cid:" in low or "(cid" in low:
        return True
    if any(tok in raw for tok in MOJIBAKE_MARKERS):
        return True
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", raw):
        return True
    if any(re.search(pattern, low) for pattern in OCR_DEBRIS_TOKEN_PATTERNS):
        return True
    return False


def _looks_like_caption_or_frontmatter(text: str) -> bool:
    clean = _clean_ocr_artifacts(text).strip()
    if not clean:
        return False
    low = _fold_text(clean).lower()
    if any(marker in low for marker in CAPTION_OR_FRONTMATTER_MARKERS):
        return True
    if "http://" in low or "https://" in low or "www." in low:
        return True
    if re.match(r"^(?:figure|table|example|chapter|appendix|contents|version)\b", low):
        return True
    if re.match(r"^(?:left|right|upper|lower)\s+(?:picture|panel|plot|diagram|graph|figure)\b", low):
        return True
    if re.match(r"^algorithm\s+\d+", low):
        return True
    return False


def _looks_fragmentary_candidate(text: str) -> bool:
    clean = _clean_ocr_artifacts(text).strip()
    if not clean:
        return True
    if _looks_like_caption_or_frontmatter(clean) or _has_ocr_debris(clean):
        return True
    low = _fold_text(clean).lower()
    meaningful = _meaningful_alpha_tokens(clean)
    if not meaningful:
        return True
    first = _fold_text(meaningful[0]).lower()
    second = _fold_text(meaningful[1]).lower() if len(meaningful) > 1 else ""
    if first in FRAGMENT_STARTERS:
        return True
    if re.search(r"\b(?:this|these|those|which|whose)\b", low):
        return True
    if re.search(r"\b(?:shown schematically|shown in|as shown|left column|right-hand|subject to)\b", low):
        return True
    if re.search(r"\b(?:corresponds|means|represents|describes|denotes|captures|models|varies|vary)\b", low):
        return True
    if first in GENERIC_META_HEADWORDS:
        return True
    if first in QUALIFIER_WORDS and second in GENERIC_META_HEADWORDS:
        return True
    return False


def _has_symbolic_math_signal(text: str) -> bool:
    clean = _clean_ocr_artifacts(text)
    if not clean:
        return False
    return bool(
        re.search(r"=|\\frac|\\sum|\\int|\\partial|\\dot|\\nabla|\^|_", clean)
        or re.search(rf"\b{LATIN_ALPHA_RE}\s*\(", clean)
        or re.search(r"\[[A-Za-z0-9][^\]]*\]", clean)
    )


def _has_strong_equation_signal(text: str) -> bool:
    clean = _clean_ocr_artifacts(text)
    if not clean:
        return False
    return bool(
        re.search(r"=|\\frac|\\sum|\\int|\\partial|\\dot|\\nabla|\^|_", clean)
        or re.search(r"\\(?:log|exp|mathrm|operatorname)\b", clean)
    )


def _looks_like_equation_prose(text: str) -> bool:
    clean = _clean_ocr_artifacts(text).strip()
    if not clean:
        return True
    if _looks_like_caption_or_frontmatter(clean):
        return True
    low = _fold_text(clean).lower()
    if clean.endswith((".", ":", "?", "!")):
        return True
    if re.match(r"^(?:as|if|in|so|then|thus|we|where|when|while|comme|si|alors|donc|ou|où|quand|lorsque)\b", low):
        return True
    if re.search(r"\b(?:imagine|point principal|souhaite montrer|spell out|suppose|transmitting|wish to show)\b", low):
        return True
    word_count = len(re.findall(LATIN_WORD_RE, clean))
    op_hits = len(re.findall(r"[=<>+\-*/\^_]", clean))
    if word_count >= 10 and op_hits <= 1:
        return True
    return False


def _looks_procedural_concept(name: str) -> bool:
    clean = _clean_ocr_artifacts(name)
    if not clean:
        return True
    if _looks_fragmentary_candidate(clean):
        return True
    low = _fold_text(clean).lower()
    toks = re.findall(r"[a-z]+", low)
    if toks and toks[0] in PROCEDURAL_CONCEPT_VERBS:
        return True
    if re.search(r"\b(etape|steps|times|using initial|valeur nouvelle|new gradient|new value)\b", low):
        return True
    if re.match(r"^[a-z]+\s+[A-Z]\b", clean):
        return True
    return False


def _looks_symbolic_math_concept(name: str) -> bool:
    clean = _normalize_candidate_phrase(name)
    if not clean:
        return True
    if clean.startswith("$$") or clean.endswith("$$"):
        return True
    if "\\begin{" in clean or "\\end{" in clean:
        return True
    if re.search(r"[=<>]", clean):
        return True

    meaningful = [_fold_text(tok).lower() for tok in _meaningful_alpha_tokens(clean)]
    if not meaningful:
        return True

    symbolic_tokens = {
        "frac", "sum", "int", "lim", "sin", "cos", "tan", "cot", "sec", "csc",
        "log", "ln", "exp", "pi", "theta", "alpha", "beta", "gamma", "delta",
        "lambda", "sigma", "omega", "left", "right", "text", "dx", "dy", "dt",
        "nx", "ny", "nz",
    }
    nounish_tokens = {
        tok for tok in meaningful
        if tok in TECHNICAL_HEADWORDS or any(tok.endswith(suf) for suf in NOUNISH_SUFFIXES)
    }
    symbolic_count = sum(1 for tok in meaningful if tok in symbolic_tokens)

    if symbolic_count >= max(1, len(meaningful) - 1) and not nounish_tokens:
        return True
    if meaningful[0] in symbolic_tokens and len(meaningful) <= 4 and not nounish_tokens:
        return True
    if all(len(tok) <= 4 for tok in meaningful) and symbolic_count >= 2 and not nounish_tokens:
        return True
    return False


def _is_generic_why(why: str, *, concept_name: str = "") -> bool:
    clean = _clean_ocr_artifacts(why).strip()
    low = _fold_text(clean).lower()
    if not clean:
        return True
    if low == _fold_text(_clean_ocr_artifacts(concept_name).strip()).lower():
        return True
    if re.search(r":\s*explain what\b", low):
        return True
    if re.search(r":\s*explain its role relative to\b", low):
        return True
    if "when it applies" in low or "how it changes reasoning" in low or "quand il s'applique" in low:
        return True
    return any(marker in low for marker in GENERIC_WHY_MARKERS)


def _is_clean_acronym(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    compact = re.sub(r"[^A-Za-z0-9]", "", _fold_text(raw))
    if not compact:
        return False
    return bool(re.fullmatch(r"[A-Z][A-Z0-9]{1,7}", compact))


def _equation_quality(eq: str) -> float:
    s = _clean_ocr_artifacts(eq)
    if not s:
        return 0.0
    op_hits = len(re.findall(r"[=<>+\-*/\^]|\\frac|\\sum|\\int|\\partial|\\dot|\\nabla", s))
    token_hits = len(re.findall(LATIN_TOKEN_UNDERSCORE_RE, s))
    weird = len(re.findall(rf"[^\x20-\x7E{LATIN_LETTER_CLASS}\u03B1-\u03C9\u0391-\u03A9\u2264\u2265\u2248\u2260\u2208\u2209\u2192\u2190\u00B1\u00B7\u221E]", s))
    base = 0.20 + 0.12 * min(4, op_hits) + 0.04 * min(8, token_hits) - 0.05 * min(4, weird)
    if "cid" in s.lower():
        base -= 0.30
    if len(s) < 6:
        base -= 0.20
    if not _has_symbolic_math_signal(s):
        base -= 0.25
    if _looks_like_equation_prose(s):
        base -= 0.35
    return float(max(0.0, min(1.0, base)))


def _is_noise_concept(name: str) -> bool:
    n = str(name or "").strip()
    if not n:
        return True
    if _is_clean_acronym(n):
        return False
    if _looks_symbolic_math_concept(n):
        return True
    if _looks_fragmentary_candidate(n):
        return True
    key = _norm_key(n)
    if not key or len(key) < 3:
        return True
    if key in NOISE_CONCEPT_KEYS or key in STOPWORDS:
        return True
    # Keep acronyms like MPC, GP, PID; filter mostly numeric/noisy short forms.
    if re.fullmatch(r"[a-z]{1,2}\d*", key):
        return True
    if re.fullmatch(r"\d+", key):
        return True
    toks = re.findall(LATIN_WORD_RE, n)
    if toks and all(len(t) <= 2 for t in toks) and len("".join(toks)) <= 4 and n.upper() != n:
        return True
    return False


def _claim_has_evidence(why: str, key_eq: List[str]) -> bool:
    w = _clean_ocr_artifacts(str(why or ""))
    if len(w) >= 28 and re.search(rf"{LATIN_ALPHA_RE}{{4,}}", w):
        return True
    for eq in list(key_eq or []):
        if _equation_quality(eq) >= 0.42:
            return True
    return False


def _canonical_equations(core_rows: List[Dict[str, Any]], eq_index: List[Dict[str, Any]], max_per_concept: int = 6) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for row in list(core_rows or []):
        nm = str(row.get("name") or "").strip()
        if not nm:
            continue
        why = str(row.get("why") or "").strip()
        evidence_snippets = [str(x).strip() for x in list(row.get("evidence_snippets") or []) if str(x).strip()]
        valid_eqs: List[str] = []
        for eq in list(row.get("key_equations") or []):
            ce = _clean_ocr_artifacts(eq)
            if ce and _equation_is_publishable(ce) and ce not in valid_eqs:
                valid_eqs.append(ce)
        if not _has_grounded_bundle(
            why,
            concept_name=nm,
            publishable_eqs=valid_eqs,
            evidence_snippets=evidence_snippets,
        ):
            continue
        out[nm] = list(valid_eqs)
    for row in list(eq_index or []):
        if not isinstance(row, dict):
            continue
        nm = str(row.get("concept") or "").strip()
        eq = _clean_ocr_artifacts(str(row.get("equation") or ""))
        if not nm or not eq:
            continue
        if _equation_is_publishable(eq) is False:
            continue
        if int(row.get("importance") or 0) < 2:
            continue
        if nm not in out:
            continue
        if eq not in out[nm]:
            out[nm].append(eq)
    for nm in list(out.keys()):
        out[nm] = out[nm][: max(1, int(max_per_concept))]
    return out


class KG2LLMOpenAICompat:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_s: int = 0,
        max_tokens: int = 6000,
        temperature: float = 0.1,
        api_key: str = "",
        reasoning_effort: str = "none",
    ):
        cleaned = str(base_url or "").rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        self.base_url = cleaned
        self.model = str(model or "").strip()
        self.timeout_s = self._coerce_timeout(timeout_s)
        self.max_tokens = int(max(256, max_tokens))
        self.temperature = float(max(0.0, min(1.0, temperature)))
        self.api_key = str(api_key or "").strip()
        reff = str(reasoning_effort or "").strip().lower()
        self.reasoning_effort = reff if reff in {"none", "low", "medium", "high"} else ""
        # Diagnostics for troubleshooting failed LLM ranking.
        self.last_error: str = ""
        self.last_status_code: Optional[int] = None
        self.last_response_text: str = ""
        self.last_content: str = ""

    @staticmethod
    def _coerce_timeout(raw_value: Any) -> Optional[float]:
        try:
            timeout_s = float(raw_value)
        except Exception:
            timeout_s = 0.0
        if timeout_s <= 0:
            return None
        return max(1.0, timeout_s)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: str = "",
        enforce_json: bool = False,
    ) -> str:
        self.last_error = ""
        self.last_status_code = None
        self.last_response_text = ""
        self.last_content = ""
        if requests is None:
            self.last_error = "requests_not_installed"
            return ""
        if not self.base_url or not self.model:
            self.last_error = "missing_base_or_model"
            return ""
        mt = int(max_tokens if max_tokens is not None else self.max_tokens)
        temp = float(temperature if temperature is not None else self.temperature)
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mt,
            "stream": False,
        }
        if self.reasoning_effort:
            # Thinking-capable models (e.g., qwen3 on Ollama) may emit only
            # internal reasoning and leave `message.content` empty unless
            # reasoning is explicitly controlled.
            payload["reasoning_effort"] = self.reasoning_effort
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if enforce_json:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout_s,
            )
            self.last_status_code = int(getattr(r, "status_code", 0) or 0)
            raw_text = str(getattr(r, "text", "") or "")
            if self.last_status_code >= 400:
                self.last_error = f"http_{self.last_status_code}"
                self.last_response_text = raw_text[:4000]
                return ""
            try:
                data = r.json()
            except Exception as exc:
                self.last_error = f"invalid_json_response: {exc}"
                self.last_response_text = raw_text[:4000]
                return ""
            try:
                content = str(data["choices"][0]["message"]["content"] or "").strip()
            except Exception as exc:
                self.last_error = f"invalid_chat_schema: {exc}"
                self.last_response_text = raw_text[:4000]
                return ""
            self.last_content = content[:4000]
            if not content:
                self.last_error = "empty_content"
            return content
        except Exception as exc:
            self.last_error = f"request_exception: {exc}"
            try:
                self.last_status_code = int(getattr(r, "status_code", 0) or 0)
                self.last_response_text = str(getattr(r, "text", "") or "")[:4000]
            except Exception:
                pass
            return ""


def _llm_preflight(llm: KG2LLMOpenAICompat) -> Tuple[bool, str]:
    out = llm.generate(
        'Return exactly {"ok":true} and nothing else.',
        max_tokens=32,
        temperature=0.0,
        system_prompt=KG2_JSON_SYSTEM_PROMPT,
        enforce_json=True,
    )
    payload = _extract_json_object(out)
    if isinstance(payload, dict) and payload.get("ok") is True:
        return True, ""

    err = str(llm.last_error or "preflight_failed").strip() or "preflight_failed"
    preview = ""
    if llm.last_response_text:
        preview = str(llm.last_response_text).strip()
    elif llm.last_content:
        preview = str(llm.last_content).strip()
    elif out:
        preview = str(out).strip()
    preview = preview.replace("\r", " ").replace("\n", " ").strip()
    if preview:
        err = f"{err}: {preview[:240]}"
    return False, err


def _read_pdf_to_markdown_marker(pdf_path: Path) -> str:
    global _MARKER_ARTIFACT_DICT
    if (
        MarkerPdfConverter is None
        or marker_create_model_dict is None
        or marker_text_from_rendered is None
    ):
        return ""
    try:
        if _MARKER_ARTIFACT_DICT is None:
            _MARKER_ARTIFACT_DICT = marker_create_model_dict()
        converter = MarkerPdfConverter(
            artifact_dict=_MARKER_ARTIFACT_DICT,
            config={
                "disable_tqdm": True,
                "extract_images": False,
                "paginate_output": False,
            },
        )
        rendered = converter(str(pdf_path))
        text, ext, _images = marker_text_from_rendered(rendered)
        if str(ext or "").strip().lower() != "md":
            return ""
        md = str(text or "").strip()
        if md:
            return _norm_text(md)
    except Exception:
        pass
    return ""


def _read_pdf_to_markdown(pdf_path: Path, extractor_mode: str = "auto") -> Tuple[str, str]:
    mode = str(extractor_mode or "auto").strip().lower()
    if mode not in {"auto", "marker", "pymupdf4llm"}:
        mode = "auto"

    readers: List[str]
    if mode == "auto":
        readers = ["marker", "pymupdf4llm"]
    else:
        readers = [mode]

    for reader_name in readers:
        try:
            if reader_name == "marker":
                md = _read_pdf_to_markdown_marker(pdf_path)
                if md:
                    return md, reader_name
            elif reader_name == "pymupdf4llm" and pymupdf4llm is not None:
                md = str(pymupdf4llm.to_markdown(str(pdf_path)) or "").strip()
                if md:
                    return _norm_text(md), reader_name
        except Exception:
            continue
    return "", ""


def _pdf_extractor_ready(extractor_mode: str) -> Tuple[bool, str]:
    mode = str(extractor_mode or "auto").strip().lower()
    if mode not in {"auto", "marker", "pymupdf4llm"}:
        mode = "auto"

    marker_ready = bool(
        MarkerPdfConverter is not None
        and marker_create_model_dict is not None
        and marker_text_from_rendered is not None
    )
    pymupdf_ready = bool(pymupdf4llm is not None)

    if mode == "marker":
        return marker_ready, "marker_not_available"
    if mode == "pymupdf4llm":
        return pymupdf_ready, "pymupdf4llm_not_available"
    if mode == "auto":
        if marker_ready or pymupdf_ready:
            return True, ""
        return False, "no_supported_pdf_extractor_available"
    return False, "unsupported_pdf_extractor_mode"


def _extract_equations(text: str, max_items: int = 120) -> List[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: List[str] = []
    seen = set()
    for ln in lines:
        if len(ln) < 6 or len(ln) > 260:
            continue
        if not _has_symbolic_math_signal(ln):
            continue
        clean = _clean_ocr_artifacts(ln)
        if not clean:
            continue
        if _looks_like_equation_prose(clean):
            continue
        if _equation_quality(clean) < 0.34:
            continue
        key = _norm_key(clean)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(clean)
        if len(out) >= max_items:
            break
    return out


def _tex_escape(text: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "^": r"\^{}",
        "~": r"\~{}",
    }
    out = str(text or "")
    for k, v in rep.items():
        out = out.replace(k, v)
    return out


def _md_to_tex(md_text: str, title: str, equations: List[str]) -> str:
    tex: List[str] = []
    tex.append(r"\documentclass[11pt]{article}")
    tex.append(r"\usepackage[utf8]{inputenc}")
    tex.append(r"\usepackage{amsmath,amssymb}")
    tex.append(r"\begin{document}")
    tex.append(r"\title{" + _tex_escape(title) + "}")
    tex.append(r"\author{kg2}")
    tex.append(r"\date{}")
    tex.append(r"\maketitle")
    for line in md_text.splitlines():
        s = line.rstrip()
        if s.startswith("# "):
            tex.append(r"\section{" + _tex_escape(s[2:].strip()) + "}")
        elif s.startswith("## "):
            tex.append(r"\subsection{" + _tex_escape(s[3:].strip()) + "}")
        elif s.startswith("### "):
            tex.append(r"\subsubsection{" + _tex_escape(s[4:].strip()) + "}")
        elif re.match(r"^\s*[-*]\s+", s):
            item = re.sub(r"^\s*[-*]\s+", "", s).strip()
            tex.append(r"\begin{itemize}\item " + _tex_escape(item) + r"\end{itemize}")
        else:
            tex.append(_tex_escape(s))
    if equations:
        tex.append(r"\section{Extracted Equations}")
        for eq in equations[:120]:
            tex.append(r"\begin{equation}")
            tex.append(_tex_escape(eq))
            tex.append(r"\end{equation}")
    tex.append(r"\end{document}")
    return "\n".join(tex).strip() + "\n"


def _normalize_candidate_phrase(text: str) -> str:
    raw = _clean_ocr_artifacts(str(text or "").replace("_", " "))
    raw = re.sub(r"^\s{0,3}#{1,4}\s+", "", raw)
    raw = re.sub(r"^\s*[-*]\s+", "", raw)
    raw = re.sub(r"\s+", " ", raw).strip(" \t:;,.|/-")
    if not raw:
        return ""
    parts = raw.split()
    while parts and parts[0].lower() in LEADING_FILLER_WORDS:
        parts.pop(0)
    while parts and parts[-1].lower() in TRAILING_FILLER_WORDS:
        parts.pop()
    return " ".join(parts).strip(" \t:;,.|/-")


def _meaningful_alpha_tokens(text: str) -> List[str]:
    toks = _find_latin_tokens(text)
    return [t for t in toks if len(re.findall(LATIN_ALPHA_RE, t)) >= 2 and _fold_text(t).lower() not in STOPWORDS]


def _candidate_token_set(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _meaningful_alpha_tokens(text):
        low = _singularize_token(_fold_text(tok).lower())
        if low and low not in STOPWORDS:
            out.add(low)
    return out


def _detect_document_language(text: str) -> str:
    toks = [_fold_text(tok).lower() for tok in _find_latin_tokens(str(text or "")[:16000])]
    if not toks:
        return "unknown"
    fr_hits = sum(1 for tok in toks if tok in FRENCH_HINT_TOKENS)
    en_hits = sum(1 for tok in toks if tok in ENGLISH_HINT_TOKENS)
    if fr_hits >= max(5, en_hits + 2):
        return "french"
    if en_hits >= max(5, fr_hits + 2):
        return "english"
    return "mixed_or_unknown"


def _equation_signal_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _candidate_token_set(text)
        if tok in TECHNICAL_HEADWORDS or any(tok.endswith(suf) for suf in NOUNISH_SUFFIXES) or len(tok) >= 5
    }


def _looks_like_isolated_variable_setup(text: str) -> bool:
    clean = _clean_ocr_artifacts(text).strip()
    if not clean or "=" not in clean:
        return False
    if re.search(r"(<=|>=|==|!=)", clean):
        return False
    lhs, rhs = clean.split("=", 1)
    lhs_tokens = _find_latin_tokens(lhs, allow_underscore=True)
    if not lhs_tokens or len(lhs_tokens) > 3:
        return False
    if any(_fold_text(tok).lower() in TECHNICAL_HEADWORDS for tok in lhs_tokens):
        return False
    rhs_tokens = _candidate_token_set(rhs)
    lhs_compact = "".join(lhs_tokens)
    if lhs_compact and len(lhs_compact) <= 6 and len(rhs_tokens) <= 2:
        return True
    if all(len(tok) <= 2 for tok in lhs_tokens) and len(rhs_tokens) <= 3:
        return True
    return False


def _looks_procedural_context(text: str) -> bool:
    clean = _clean_ocr_artifacts(text).strip()
    if not clean:
        return False
    low = _fold_text(clean).lower()
    first_match = re.match(r"^(?:\d+[\).:]?\s+)?([a-z]+)\b", low)
    if first_match and first_match.group(1) in PROCEDURAL_CONTEXT_STARTERS:
        starter = first_match.group(1)
        remainder = low[first_match.end() :].strip()
        if (
            starter in {"algorithm", "algorithme", "assign", "else", "elseif", "elsif", "etape", "if", "initialize", "initialise", "input", "let", "loop", "output", "repeat", "repeter", "return", "step", "until", "update"}
            or clean.endswith(":")
            or re.search(r"\b(?:calculer|choose|choisir|compute|decide|determine|determiner|draw|find|initialize|initialise|let|make|return|sample|set|solve|take|trouver|update|use|utiliser)\b", remainder)
        ):
            return True
    if re.match(r"^(?:step\s+\d+|etape\s+\d+|\d+[\).])\s+", low):
        return True
    if any(re.search(pattern, low) for pattern in PROCEDURAL_CONTEXT_PATTERNS):
        return True
    if re.search(r":=|<-|->|=>", clean):
        return True
    if re.match(r"^(?:if|else|elif|while|repeat|until|return|input|output)\b", low) and (
        clean.endswith(":")
        or re.search(r"\b(?:then|else|do)\b", low)
        or re.search(r":=|<-|->|=>", clean)
    ):
        return True
    if _looks_like_isolated_variable_setup(clean):
        return True
    return False


def _equation_like_line(line: str) -> bool:
    clean = _clean_ocr_artifacts(line)
    if not clean:
        return False
    if not _has_symbolic_math_signal(clean):
        return False
    if _looks_like_equation_prose(clean):
        return False
    return True


def _headword_context_candidate_rows(
    text: str,
    *,
    source: str,
    context_hint: str = "",
    score_boost: float = 0.0,
    source_families: Optional[List[str]] = None,
    equation_terms: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seg in _sentence_like_segments(text, max_segments=220):
        if _looks_procedural_context(seg):
            continue
        tokens = _find_latin_tokens(seg)
        if len(tokens) < 2:
            continue
        local: List[Tuple[str, float]] = []
        for idx, tok in enumerate(tokens):
            low = _fold_text(tok).lower()
            if not (low in TECHNICAL_HEADWORDS or any(low.endswith(suf) for suf in NOUNISH_SUFFIXES)):
                continue
            start = idx
            while start > 0 and idx - start < 3:
                prev = tokens[start - 1]
                plow = _fold_text(prev).lower()
                if plow in STOPWORDS or plow in CONCEPT_CUE_VERBS or plow in PROCEDURAL_CONCEPT_VERBS:
                    break
                start -= 1
            phrase = " ".join(tokens[start : idx + 1])
            scored_row = _candidate_phrase_score(phrase, source=source)
            if scored_row is None:
                continue
            local.append((scored_row[0], float(scored_row[1]) + float(score_boost)))
        local = sorted(local, key=lambda row: (-float(row[1]), str(row[0]).lower()))
        seen_local = set()
        kept = 0
        for text_row, score_row in local:
            key = _norm_key(text_row)
            if not key or key in seen_local:
                continue
            seen_local.add(key)
            row: Dict[str, Any] = {
                "text": text_row,
                "score": score_row,
                "source": source,
                "context": context_hint or seg[:160],
            }
            if source_families:
                row["source_families"] = list(source_families)
            if equation_terms:
                row["equation_terms"] = sorted(set(equation_terms))
            rows.append(row)
            kept += 1
            if kept >= 3:
                break
    return rows


def _candidate_phrase_score(
    phrase: str,
    *,
    source: str,
    left_context: str = "",
    right_context: str = "",
) -> Optional[Tuple[str, float]]:
    cand = _normalize_candidate_phrase(phrase)
    if not cand:
        return None
    if _looks_fragmentary_candidate(cand):
        return None
    if _has_ocr_debris(cand) or _has_unmatched_punctuation(cand) or _looks_procedural_concept(cand):
        return None
    if _is_noise_concept(cand):
        return None

    alpha_tokens = _find_latin_tokens(cand)
    meaningful = _meaningful_alpha_tokens(cand)
    if not alpha_tokens or not meaningful:
        return None

    if len(alpha_tokens) > 1:
        if len(meaningful) < 2 or len(meaningful) > 6:
            return None
    elif not (
        _is_clean_acronym(cand)
        or (source in {"heading", "clause_subject", "clause_headword", "clause_named"} and len(meaningful[0]) >= 5)
    ):
        return None

    if len(alpha_tokens) > 6 and not _is_clean_acronym(cand):
        return None

    alpha_chars = len(re.findall(LATIN_ALPHA_RE, cand))
    symbol_chars = len(re.findall(rf"[^{LATIN_LETTER_CLASS}0-9\s\-]", cand))
    if alpha_chars < 4 and not _is_clean_acronym(cand):
        return None
    if symbol_chars > max(1, alpha_chars // 5):
        return None

    first = _fold_text(meaningful[0]).lower()
    last = _fold_text(meaningful[-1]).lower()
    if first in PROCEDURAL_CONCEPT_VERBS:
        return None
    if last in TRAILING_FILLER_WORDS or last in CONCEPT_CUE_VERBS:
        return None
    if _looks_procedural_context(cand):
        return None

    score = float(len(meaningful))
    if source == "heading":
        score += 3.0
    elif source == "clause_subject":
        score += 2.8
    elif source == "clause_headword":
        score += 2.7
    elif source == "clause_named":
        score += 2.5
    elif source == "equation_neighbor":
        score += 2.3
    elif source == "sentence_headword":
        score += 1.8
    elif source == "sentence":
        score += 1.5
    elif source == "equation":
        score += 0.8

    if _is_clean_acronym(cand):
        score += 2.5
    left_fold = _fold_text(left_context).lower()
    right_fold = _fold_text(right_context).lower()
    cand_fold = _fold_text(cand).lower()
    if left_fold in LEADING_FILLER_WORDS:
        score += 0.4
    if right_fold in CONCEPT_CUE_VERBS:
        score += 0.9
    if any(f" {marker} " in f" {cand_fold} " for marker in ("de", "des", "du", "for", "of", "pour", "with")):
        score += 0.5
    if any(_fold_text(tok).lower() in PHRASE_CONNECTORS for tok in alpha_tokens[1:-1]):
        score += 0.2
    if last in TECHNICAL_HEADWORDS or any(last.endswith(suf) for suf in NOUNISH_SUFFIXES):
        score += 1.1
    if re.search(r"\b[A-Z]{2,}\b", cand):
        score += 0.5
    return cand, score


def _rank_phrase_candidates(
    scored: List[Tuple[str, float]],
    *,
    k: int,
) -> List[str]:
    agg: Dict[str, Dict[str, Any]] = {}
    for text, score in scored:
        key = _norm_key(text)
        if not key:
            continue
        row = agg.get(key)
        if row is None:
            agg[key] = {"text": text, "best": float(score), "count": 1}
            continue
        row["count"] = int(row.get("count", 0)) + 1
        if float(score) > float(row.get("best", 0.0)):
            row["best"] = float(score)
            row["text"] = text
    ranked = sorted(
        agg.values(),
        key=lambda row: (
            -float(row.get("best", 0.0)),
            -int(row.get("count", 0)),
            -len(str(row.get("text") or "")),
            str(row.get("text") or "").lower(),
        ),
    )
    return [str(row.get("text") or "") for row in ranked[: max(1, int(k))] if str(row.get("text") or "").strip()]


def _source_family(source: str) -> str:
    src = str(source or "").strip().lower()
    if src == "heading":
        return "heading"
    if src == "equation":
        return "equation"
    if src == "equation_neighbor":
        return "equation"
    return "prose"


def _aggregate_candidate_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    agg: Dict[str, Dict[str, Any]] = {}
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or "").strip()
        key = _norm_key(text)
        if not key:
            continue
        score = float(row.get("score") or 0.0)
        count = max(1, int(row.get("count") or 1))
        entry = agg.get(key)
        if entry is None:
            entry = {
                "text": text,
                "best_score": score,
                "count": 0,
                "source_families": set(),
                "contexts": set(),
                "sections": set(),
                "equation_terms": set(),
            }
            agg[key] = entry
        entry["count"] = int(entry.get("count", 0)) + count
        if score >= float(entry.get("best_score", 0.0)):
            entry["best_score"] = score
            entry["text"] = text

        families = row.get("source_families")
        if isinstance(families, (list, tuple, set)):
            for family in families:
                fam = str(family or "").strip().lower()
                if fam:
                    entry["source_families"].add(fam)
        else:
            fam = _source_family(str(row.get("source") or ""))
            if fam:
                entry["source_families"].add(fam)

        contexts = row.get("contexts")
        if isinstance(contexts, (list, tuple, set)):
            for context in contexts:
                clean_context = _norm_key(str(context or ""))
                if clean_context:
                    entry["contexts"].add(clean_context)
        else:
            clean_context = _norm_key(str(row.get("context") or ""))
            if clean_context:
                entry["contexts"].add(clean_context)

        sections = row.get("sections")
        if isinstance(sections, (list, tuple, set)):
            for section in sections:
                clean_section = _norm_key(str(section or ""))
                if clean_section:
                    entry["sections"].add(clean_section)
        else:
            clean_section = _norm_key(str(row.get("section") or ""))
            if clean_section:
                entry["sections"].add(clean_section)
        eq_terms = row.get("equation_terms")
        if isinstance(eq_terms, (list, tuple, set)):
            for term in eq_terms:
                clean_term = _singularize_token(str(term or "").lower())
                if clean_term and clean_term not in STOPWORDS:
                    entry["equation_terms"].add(clean_term)
    return list(agg.values())


def _build_candidate_consistency_features(
    *,
    title: str,
    sections: List[Dict[str, Any]],
    equations: List[str],
    md_text: str,
) -> Dict[str, Any]:
    title_tokens = _candidate_token_set(title)
    title_key = _normalized_title_key(title)
    title_acronyms = set(_acronym_forms(title))
    section_vocab: Counter[str] = Counter()
    equation_vocab: Counter[str] = Counter()
    explanatory_vocab: Counter[str] = Counter()
    explanatory_sentences: List[str] = []

    for section in list(sections or []):
        heading = str(section.get("heading") or "").strip()
        for tok in _candidate_token_set(heading):
            section_vocab[tok] += 1

    for eq in list(equations or []):
        for tok in _equation_signal_tokens(eq):
            equation_vocab[tok] += 1

    for sent in _sentence_like_segments(md_text, max_segments=500):
        if _looks_procedural_context(sent):
            continue
        if not re.search(
            r"\b(is|are|denotes|refers to|means|describes|defines|captures|models|represents|corresponds to|called|known as|termed|est|sont|designe|definit|signifie|represente|correspond a|modelise|appele|nomme)\b",
            sent,
            re.IGNORECASE,
        ):
            continue
        explanatory_sentences.append(sent)
        for tok in _candidate_token_set(sent):
            explanatory_vocab[tok] += 1

    return {
        "title_tokens": title_tokens,
        "title_key": title_key,
        "title_acronyms": title_acronyms,
        "section_vocab": section_vocab,
        "equation_vocab": equation_vocab,
        "explanatory_vocab": explanatory_vocab,
        "explanatory_sentences": explanatory_sentences,
    }


def _candidate_sentence_support(candidate: str, sentences: List[str]) -> int:
    cand = _normalize_candidate_phrase(candidate)
    if not cand:
        return 0
    cand_key = _normalized_title_key(cand)
    cand_tokens = _candidate_token_set(cand)
    hits = 0
    for sent in list(sentences or []):
        low = _fold_text(str(sent or "")).lower()
        if _fold_text(cand).lower() in low:
            hits += 1
            continue
        sent_key = _normalized_title_key(sent)
        if cand_key and cand_key and cand_key in sent_key:
            hits += 1
            continue
        sent_tokens = _candidate_token_set(sent)
        if cand_tokens and len(cand_tokens & sent_tokens) >= max(1, min(len(cand_tokens), 2)):
            hits += 1
    return hits


def _candidate_consistency_boost(entry: Dict[str, Any], features: Dict[str, Any]) -> float:
    text = str(entry.get("text") or "").strip()
    if not text:
        return 0.0
    tokens = _candidate_token_set(text)
    title_key = _normalized_title_key(text)
    acronyms = set(_acronym_forms(text))
    boost = 0.0

    title_tokens = set(features.get("title_tokens") or set())
    if title_key and title_key == str(features.get("title_key") or ""):
        boost += 1.25
    if tokens & title_tokens:
        boost += 0.50 + 0.20 * min(2, len(tokens & title_tokens) - 1)
    if acronyms & set(features.get("title_acronyms") or set()):
        boost += 0.50

    section_vocab = features.get("section_vocab") or Counter()
    section_hits = sum(int(section_vocab.get(tok, 0)) for tok in tokens)
    if section_hits > 0:
        boost += min(1.10, 0.22 * float(section_hits))

    eq_vocab = features.get("equation_vocab") or Counter()
    eq_terms = set(entry.get("equation_terms") or set())
    eq_overlap = tokens & set(tok for tok, cnt in eq_vocab.items() if int(cnt) > 0)
    eq_overlap |= eq_terms & set(eq_vocab.keys())
    if eq_overlap:
        boost += min(1.20, 0.35 * float(len(eq_overlap)))

    explanatory_vocab = features.get("explanatory_vocab") or Counter()
    repeated_hits = sum(1 for tok in tokens if int(explanatory_vocab.get(tok, 0)) >= 2)
    if repeated_hits > 0:
        boost += min(1.10, 0.32 * float(repeated_hits))
    sentence_support = _candidate_sentence_support(text, list(features.get("explanatory_sentences") or []))
    if sentence_support >= 2:
        boost += min(0.90, 0.20 * float(sentence_support))
    return boost


def _section_candidate_rank(entry: Dict[str, Any], *, consistency: float = 0.0) -> float:
    score = float(entry.get("best_score") or 0.0)
    score += 0.30 * min(5.0, math.log1p(max(1, int(entry.get("count") or 1))))
    score += 0.45 * max(0, len(set(entry.get("source_families") or [])) - 1)
    score += 0.10 * min(3, len(set(entry.get("contexts") or [])))
    score += float(consistency)
    return score


def _document_candidate_rank(entry: Dict[str, Any], *, consistency: float = 0.0) -> float:
    best_score = float(entry.get("best_score") or 0.0)
    count = max(1, int(entry.get("count") or 1))
    families = set(entry.get("source_families") or [])
    sections = set(entry.get("sections") or [])
    contexts = set(entry.get("contexts") or [])

    score = best_score
    score += 0.55 * min(6.0, math.log1p(count))
    score += 0.90 * max(0, len(sections) - 1)
    score += 1.15 * max(0, len(families) - 1)
    score += 0.12 * min(5, len(contexts))
    if {"heading", "prose"}.issubset(families):
        score += 0.80
    if {"prose", "equation"}.issubset(families):
        score += 0.85
    if {"heading", "equation"}.issubset(families):
        score += 0.45
    score += float(consistency)
    return score


def _sentence_like_segments(text: str, *, max_segments: int = 700) -> List[str]:
    out: List[str] = []
    for raw_line in str(text or "").splitlines():
        line = str(raw_line or "").strip()
        if not line:
            continue
        line = re.sub(r"^\s{0,3}#{1,4}\s+", "", line)
        line = re.sub(r"^\s*[-*]\s+", "", line)
        parts = re.split(r"(?<=[\.\?!;:])\s+", line)
        for part in parts:
            seg = _clean_ocr_artifacts(part).strip()
            if len(seg) < 18 or len(seg) > 240:
                continue
            out.append(seg)
            if len(out) >= max_segments:
                return out
    return out


def _representative_document_sample(md_text: str, *, max_chars: int = 12000) -> str:
    text = str(md_text or "").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    sections = _split_markdown_sections(text)
    if not sections:
        head_take = max(1500, min(len(text), max_chars // 3))
        mid_take = max(1200, min(len(text) // 4, max_chars // 3))
        tail_take = max(1500, min(len(text), max_chars - head_take - mid_take))
        mid_start = max(0, (len(text) // 2) - (mid_take // 2))
        sample = "\n\n".join(
            part.strip()
            for part in [
                text[:head_take],
                text[mid_start : mid_start + mid_take],
                text[max(0, len(text) - tail_take) :],
            ]
            if part.strip()
        )
        return sample[:max_chars]

    take_count = max(3, min(9, len(sections)))
    chosen_idx = sorted({int(round(i * (len(sections) - 1) / float(max(1, take_count - 1)))) for i in range(take_count)})
    parts: List[str] = []
    seen = set()
    budget = max_chars
    for idx in chosen_idx:
        section = sections[idx]
        heading = str(section.get("heading_md") or "").strip()
        body = str(section.get("body") or "").strip()
        section_text = "\n".join(x for x in [heading, body[:1400]] if x).strip()
        key = _norm_key(section_text)
        if not section_text or not key or key in seen:
            continue
        seen.add(key)
        if parts and budget <= 300:
            break
        piece = section_text[: max(200, min(len(section_text), budget))]
        parts.append(piece)
        budget -= len(piece) + 2
    sample = "\n\n".join(parts).strip()
    return sample[:max_chars]


def _candidate_seed_rows(candidates: Optional[List[str]], *, limit: int) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    seen = set()
    for cand in list(candidates or []):
        name = str(cand or "").strip()
        if not name or _is_noise_concept(name) or _looks_procedural_concept(name):
            continue
        key = _norm_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        seeds.append(
            {
                "name": name,
                "priority_rank": len(seeds) + 1,
                "why": "",
                "prerequisites": [],
                "bloom_start": "understand",
                "key_equations": [],
            }
        )
        if len(seeds) >= max(1, int(limit)):
            break
    return seeds


def _chunk_section_body(body: str, *, target_chars: int = 1800, max_chars: int = 2800) -> List[str]:
    clean_body = str(body or "").strip()
    if not clean_body:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", clean_body) if p.strip()]
    if len(paragraphs) <= 1 and len(clean_body) > max_chars:
        paragraphs = _sentence_like_segments(clean_body, max_segments=400)
    if not paragraphs:
        return [clean_body]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for para in paragraphs:
        piece = str(para or "").strip()
        if not piece:
            continue
        piece_len = len(piece)
        if current and (current_len + piece_len > target_chars or current_len >= max_chars):
            chunks.append("\n\n".join(current).strip())
            current = [piece]
            current_len = piece_len
            continue
        current.append(piece)
        current_len += piece_len + 2
        if current_len >= max_chars:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_len = 0
    if current:
        chunks.append("\n\n".join(current).strip())
    return [chunk for chunk in chunks if chunk]


def _split_markdown_sections(md_text: str) -> List[Dict[str, Any]]:
    base_sections: List[Dict[str, Any]] = []
    current_heading = ""
    current_level = 1
    current_body: List[str] = []

    def _flush_section() -> None:
        heading = _clean_ocr_artifacts(current_heading).strip()
        body = _norm_text("\n".join(current_body))
        if not heading and not body:
            return
        base_sections.append(
            {
                "heading": heading,
                "level": int(max(1, current_level)),
                "body": body,
            }
        )

    for raw_line in str(md_text or "").splitlines():
        match = re.match(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$", raw_line)
        if match:
            _flush_section()
            current_heading = str(match.group(2) or "").strip()
            current_level = len(str(match.group(1) or "#"))
            current_body = []
            continue
        current_body.append(raw_line)
    _flush_section()

    if not base_sections:
        fallback_chunks = _chunk_section_body(str(md_text or ""))
        if not fallback_chunks:
            return []
        base_sections = [{"heading": "", "level": 1, "body": chunk} for chunk in fallback_chunks]

    sections: List[Dict[str, Any]] = []
    counter = 0
    for section_idx, section in enumerate(base_sections, start=1):
        heading = str(section.get("heading") or "").strip()
        level = int(section.get("level") or 1)
        body = str(section.get("body") or "").strip()
        chunks = _chunk_section_body(body) if body else [""]
        if not chunks:
            chunks = [""]
        base_key = _norm_key(heading) or f"section{section_idx}"
        heading_md = f"{'#' * max(1, level)} {heading}" if heading else ""
        for chunk_idx, chunk in enumerate(chunks, start=1):
            counter += 1
            sections.append(
                {
                    "section_key": f"{base_key}_{chunk_idx}_{counter}",
                    "heading": heading,
                    "heading_md": heading_md,
                    "body": str(chunk or "").strip(),
                    "include_heading": bool(heading) and chunk_idx == 1,
                }
            )
    return sections


def _cue_context_words(text: str, start: int, end: int) -> Tuple[str, str]:
    left_tokens = _find_latin_tokens(str(text or "")[: max(0, int(start))])
    right_tokens = _find_latin_tokens(str(text or "")[max(0, int(end)) :])
    left = left_tokens[-1] if left_tokens else ""
    right = right_tokens[0] if right_tokens else ""
    return left, right


def _clause_segments(sentence: str) -> List[str]:
    parts = re.split(r"\s*(?:;|,|\bwhich\b|\bthat\b|\bwhere\b|\bwhile\b|\bqui\b|\bque\b|\bou\b|\boù\b|\blorsque\b|\bquand\b)\s*", str(sentence or ""), flags=re.IGNORECASE)
    out: List[str] = []
    for part in parts:
        clean = _clean_ocr_artifacts(part).strip()
        if len(clean) < 14 or len(clean) > 240:
            continue
        out.append(clean)
    return out


def _structured_clause_candidate_rows(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    headword_alt = "|".join(sorted({re.escape(x) for x in CONCEPT_HEADWORD_TYPES}, key=len, reverse=True))
    cue_patterns = [
        (
            re.compile(
                rf"\b({LATIN_TOKEN_RE}(?:\s+{LATIN_TOKEN_RE}){{0,5}})\s+"
                r"(is|are|was|were|denotes|denote|refers to|means|describes|defines|captures|models|represents|corresponds to|est|sont|designe|definit|signifie|represente|correspond a|modelise)\b",
                re.IGNORECASE,
            ),
            "clause_subject",
            1.2,
            1,
        ),
        (
            re.compile(
                rf"\b(?:the|a|an|le|la|les|un|une|des)\s+({LATIN_TOKEN_RE}(?:\s+{LATIN_TOKEN_RE}){{0,4}}\s+(?:"
                + headword_alt
                + r"))\b",
                re.IGNORECASE,
            ),
            "clause_headword",
            1.0,
            1,
        ),
        (
            re.compile(
                rf"\b(?:called|known as|termed|appele|nomme)\s+({LATIN_TOKEN_RE}(?:\s+{LATIN_TOKEN_RE}){{0,5}})\b",
                re.IGNORECASE,
            ),
            "clause_named",
            0.9,
            1,
        ),
    ]

    for seg in _sentence_like_segments(text):
        if _looks_procedural_context(seg):
            continue
        local: List[Tuple[str, float]] = []
        for clause in _clause_segments(seg):
            if _looks_procedural_context(clause):
                continue
            for rx, source, boost, group_idx in cue_patterns:
                for match in rx.finditer(clause):
                    phrase = str(match.group(group_idx) or "").strip()
                    left, right = _cue_context_words(clause, match.start(group_idx), match.end(group_idx))
                    scored_row = _candidate_phrase_score(
                        phrase,
                        source=source,
                        left_context=left,
                        right_context=right,
                    )
                    if scored_row is None:
                        continue
                    local.append((scored_row[0], float(scored_row[1]) + float(boost)))
        local = sorted(local, key=lambda row: (-float(row[1]), str(row[0]).lower()))
        kept = 0
        seen_local = set()
        for text_row, score_row in local:
            key = _norm_key(text_row)
            if not key or key in seen_local:
                continue
            seen_local.add(key)
            rows.append(
                {
                    "text": text_row,
                    "score": score_row,
                    "source": "prose",
                    "context": seg[:160],
                }
            )
            kept += 1
            if kept >= 3:
                break
    return rows


def _structured_clause_candidates(text: str, *, k: int = 30) -> List[str]:
    scored = [(str(row.get("text") or ""), float(row.get("score") or 0.0)) for row in _structured_clause_candidate_rows(text)]
    return _rank_phrase_candidates(scored, k=k)


def _heading_candidate_rows(md_text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ln in md_text.splitlines():
        m = re.match(r"^\s{0,3}#{1,4}\s+(.+?)\s*$", ln)
        if not m:
            continue
        raw = m.group(1).strip()
        if _looks_procedural_context(raw):
            continue
        for part in re.split(r"\s+[|/:-]\s+|:\s+|\s+-\s+", raw):
            scored_row = _candidate_phrase_score(part, source="heading")
            if scored_row is not None:
                rows.append(
                    {
                        "text": scored_row[0],
                        "score": scored_row[1],
                        "source": "heading",
                        "context": raw[:160],
                    }
                )
    return rows


def _heading_candidates(md_text: str) -> List[str]:
    scored = [(str(row.get("text") or ""), float(row.get("score") or 0.0)) for row in _heading_candidate_rows(md_text)]
    return _rank_phrase_candidates(scored, k=48)


def _keyword_candidates(text: str, k: int = 30) -> List[str]:
    return _structured_clause_candidates(text, k=k)


def _equation_term_rows(equations: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for eq in equations:
        clean = _clean_ocr_artifacts(eq)
        if not clean or _has_ocr_debris(clean):
            continue
        if _looks_like_isolated_variable_setup(clean):
            continue
        tokens = _find_latin_tokens(clean)
        if len(tokens) < 2:
            continue
        eq_terms = sorted(_equation_signal_tokens(clean))
        for start in range(len(tokens)):
            for width in range(2, min(4, len(tokens) - start) + 1):
                phrase = " ".join(tokens[start : start + width])
                scored_row = _candidate_phrase_score(phrase, source="equation")
                if scored_row is not None:
                    rows.append(
                        {
                            "text": scored_row[0],
                            "score": scored_row[1],
                            "source": "equation",
                            "context": clean[:160],
                            "equation_terms": eq_terms,
                        }
                    )
    return rows


def _equation_terms(equations: List[str], k: int = 24) -> List[str]:
    scored = [(str(row.get("text") or ""), float(row.get("score") or 0.0)) for row in _equation_term_rows(equations)]
    return _rank_phrase_candidates(scored, k=k)


def _nearest_non_equation_line(lines: List[str], start_idx: int, step: int) -> str:
    idx = int(start_idx) + int(step)
    while 0 <= idx < len(lines):
        clean = _clean_ocr_artifacts(lines[idx]).strip()
        if clean and not _equation_like_line(clean) and not _looks_like_page_marker(clean):
            return clean
        idx += int(step)
    return ""


def _equation_neighborhood_candidate_rows(text: str, *, max_equations: int = 32) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    lines = [str(line or "").strip() for line in str(text or "").splitlines()]
    eq_seen = 0
    for idx, raw in enumerate(lines):
        clean = _clean_ocr_artifacts(raw).strip()
        if not clean or not _equation_like_line(clean):
            continue
        if _equation_quality(clean) < 0.34 or _looks_like_isolated_variable_setup(clean):
            continue
        eq_seen += 1
        if eq_seen > max(1, int(max_equations)):
            break
        prev_line = _nearest_non_equation_line(lines, idx, -1)
        next_line = _nearest_non_equation_line(lines, idx, 1)
        eq_terms = _equation_signal_tokens(clean)
        for neighbor in [prev_line, next_line]:
            if not neighbor or _looks_procedural_context(neighbor):
                continue
            local_rows = _structured_clause_candidate_rows(neighbor)
            local_rows.extend(
                _headword_context_candidate_rows(
                    neighbor,
                    source="equation_neighbor",
                    context_hint=neighbor[:160],
                    score_boost=1.10,
                    source_families=["prose", "equation"],
                    equation_terms=eq_terms,
                )
            )
            for row in local_rows:
                if not isinstance(row, dict):
                    continue
                merged = dict(row)
                merged["score"] = float(merged.get("score") or 0.0) + 0.75
                merged["context"] = neighbor[:160]
                merged["equation_terms"] = sorted(set(eq_terms) | set(merged.get("equation_terms") or []))
                merged["source_families"] = list(set(merged.get("source_families") or []) | {"prose", "equation"})
                rows.append(merged)
    return rows


def _candidate_text_similarity(a: str, b: str) -> float:
    a_tokens = _candidate_token_set(a)
    b_tokens = _candidate_token_set(b)
    if not a_tokens or not b_tokens:
        return 0.0
    overlap = len(a_tokens & b_tokens)
    return float(overlap) / float(max(1, min(len(a_tokens), len(b_tokens))))


def _candidate_entries_match(cluster: Dict[str, Any], entry: Dict[str, Any]) -> bool:
    cluster_names = list(cluster.get("aliases") or []) + [str(cluster.get("text") or "")]
    entry_names = list(entry.get("aliases") or []) + [str(entry.get("text") or "")]
    c_norm, c_title, c_acr = _cluster_match_fields(cluster_names)
    e_norm, e_title, e_acr = _cluster_match_fields(entry_names)
    if (c_norm & e_norm) or (c_title & e_title):
        return True
    if (c_acr & e_acr) or (c_acr & {x.upper() for x in e_norm if 2 <= len(x) <= 8}) or (e_acr & {x.upper() for x in c_norm if 2 <= len(x) <= 8}):
        return True
    if _candidate_text_similarity(str(cluster.get("text") or ""), str(entry.get("text") or "")) >= 0.75:
        return True
    c_eq = set(cluster.get("equation_terms") or set())
    e_eq = set(entry.get("equation_terms") or set())
    if c_eq and e_eq and len(c_eq & e_eq) >= max(1, min(len(c_eq), len(e_eq), 2)):
        cluster_tokens = _candidate_token_set(str(cluster.get("text") or ""))
        entry_tokens = _candidate_token_set(str(entry.get("text") or ""))
        shared_tokens = len(cluster_tokens & entry_tokens)
        if shared_tokens >= 2 and _candidate_text_similarity(str(cluster.get("text") or ""), str(entry.get("text") or "")) >= 0.60:
            return True
    return False


def _cluster_candidate_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(
        [dict(entry) for entry in list(entries or []) if isinstance(entry, dict)],
        key=lambda entry: (
            -float(entry.get("rank_score") or entry.get("best_score") or 0.0),
            -int(entry.get("count") or 0),
            str(entry.get("text") or "").lower(),
        ),
    )
    clusters: List[Dict[str, Any]] = []
    for entry in ordered:
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        entry.setdefault("aliases", [text])
        entry.setdefault("equation_terms", set(entry.get("equation_terms") or []))
        target: Optional[Dict[str, Any]] = None
        for cluster in clusters:
            if _candidate_entries_match(cluster, entry):
                target = cluster
                break
        if target is None:
            new_entry = dict(entry)
            new_entry["aliases"] = _merge_unique_texts(list(entry.get("aliases") or []) + [text], max_items=10)
            new_entry["source_families"] = set(entry.get("source_families") or [])
            new_entry["contexts"] = set(entry.get("contexts") or [])
            new_entry["sections"] = set(entry.get("sections") or [])
            new_entry["equation_terms"] = set(entry.get("equation_terms") or [])
            clusters.append(new_entry)
            continue

        candidate_names = list(target.get("aliases") or []) + list(entry.get("aliases") or []) + [text, str(target.get("text") or "")]
        target["aliases"] = _merge_unique_texts(candidate_names, max_items=12)
        target["count"] = int(target.get("count") or 0) + int(entry.get("count") or 1)
        target["source_families"] = set(target.get("source_families") or set()) | set(entry.get("source_families") or set())
        target["contexts"] = set(target.get("contexts") or set()) | set(entry.get("contexts") or set())
        target["sections"] = set(target.get("sections") or set()) | set(entry.get("sections") or set())
        target["equation_terms"] = set(target.get("equation_terms") or set()) | set(entry.get("equation_terms") or set())
        if float(entry.get("best_score") or 0.0) > float(target.get("best_score") or 0.0):
            target["best_score"] = float(entry.get("best_score") or 0.0)
        cand_name = max(
            [str(target.get("text") or ""), text],
            key=lambda name: (_canonical_name_score(name), float(entry.get("rank_score") or entry.get("best_score") or 0.0)),
        )
        if cand_name:
            target["text"] = cand_name
    return clusters


def _build_document_candidate_bundle(
    title: str,
    md_text: str,
    equations: List[str],
    *,
    shortlist_items: int,
) -> Dict[str, Any]:
    sections = _split_markdown_sections(md_text)
    shortlist_target = max(20, min(40, int(shortlist_items)))
    raw_target = max(80, min(150, shortlist_target * 4))
    if not sections:
        heads = _heading_candidates(md_text)
        keys = _keyword_candidates(md_text, k=raw_target)
        eq_terms = _equation_terms(equations, k=raw_target)
        fallback_raw = _merge_dedup(heads + keys + eq_terms, max_items=raw_target)
        return {
            "raw_candidates": fallback_raw[:raw_target],
            "shortlist": fallback_raw[:shortlist_target],
        }

    global_rows: List[Dict[str, Any]] = []
    per_section_cap = max(8, min(22, int(math.ceil(raw_target / max(1, len(sections)) + 2))))
    per_section_eq_cap = max(8, min(28, int(shortlist_target)))
    consistency_features = _build_candidate_consistency_features(
        title=title,
        sections=sections,
        equations=equations,
        md_text=md_text,
    )

    for section in sections:
        local_rows: List[Dict[str, Any]] = []
        section_key = str(section.get("section_key") or "").strip()
        heading_md = str(section.get("heading_md") or "").strip()
        body = str(section.get("body") or "").strip()

        if bool(section.get("include_heading")) and heading_md:
            for row in _heading_candidate_rows(heading_md):
                row["section"] = section_key
                local_rows.append(row)

        if body:
            for row in _structured_clause_candidate_rows(body):
                row["section"] = section_key
                local_rows.append(row)
            for row in _headword_context_candidate_rows(body, source="sentence_headword", context_hint=body[:160], score_boost=0.35):
                row["section"] = section_key
                local_rows.append(row)
            local_equations = _extract_equations(body, max_items=per_section_eq_cap)
            for row in _equation_term_rows(local_equations):
                row["section"] = section_key
                local_rows.append(row)
            for row in _equation_neighborhood_candidate_rows(body, max_equations=per_section_eq_cap):
                row["section"] = section_key
                local_rows.append(row)

        local_agg = _aggregate_candidate_rows(local_rows)
        ranked_local = sorted(
            local_agg,
            key=lambda entry: (
                -_section_candidate_rank(entry, consistency=_candidate_consistency_boost(entry, consistency_features)),
                -len(set(entry.get("source_families") or [])),
                -int(entry.get("count") or 0),
                -len(str(entry.get("text") or "")),
                str(entry.get("text") or "").lower(),
            ),
        )
        for entry in ranked_local[:per_section_cap]:
            global_rows.append(
                {
                    "text": str(entry.get("text") or ""),
                    "score": float(entry.get("best_score") or 0.0),
                    "count": int(entry.get("count") or 1),
                    "source_families": list(set(entry.get("source_families") or [])),
                    "contexts": list(set(entry.get("contexts") or [])),
                    "sections": [section_key],
                    "equation_terms": list(set(entry.get("equation_terms") or [])),
                }
            )

    for row in _equation_term_rows(equations):
        global_rows.append(
            {
                "text": str(row.get("text") or ""),
                "score": float(row.get("score") or 0.0),
                "count": 1,
                "source_families": ["equation"],
                "contexts": [str(row.get("context") or "")],
                "sections": [],
                "equation_terms": list(set(row.get("equation_terms") or [])),
            }
        )
    for row in _equation_neighborhood_candidate_rows(md_text, max_equations=min(64, raw_target)):
        global_rows.append(
            {
                "text": str(row.get("text") or ""),
                "score": float(row.get("score") or 0.0),
                "count": 1,
                "source_families": list(set(row.get("source_families") or [])),
                "contexts": [str(row.get("context") or "")],
                "sections": [],
                "equation_terms": list(set(row.get("equation_terms") or [])),
            }
        )

    doc_agg = _aggregate_candidate_rows(global_rows)
    ranked_stage_a = sorted(
        doc_agg,
        key=lambda entry: (
            -_document_candidate_rank(entry, consistency=_candidate_consistency_boost(entry, consistency_features)),
            -len(set(entry.get("source_families") or [])),
            -len(set(entry.get("sections") or [])),
            -int(entry.get("count") or 0),
            -len(str(entry.get("text") or "")),
            str(entry.get("text") or "").lower(),
        ),
    )
    stage_a_entries: List[Dict[str, Any]] = []
    stage_a_texts: List[str] = []
    seen_stage_a = set()
    for entry in ranked_stage_a:
        text = str(entry.get("text") or "").strip()
        key = _norm_key(text)
        if not text or not key or key in seen_stage_a:
            continue
        seen_stage_a.add(key)
        enriched = dict(entry)
        enriched["rank_score"] = _document_candidate_rank(entry, consistency=_candidate_consistency_boost(entry, consistency_features))
        stage_a_entries.append(enriched)
        stage_a_texts.append(text)
        if len(stage_a_entries) >= raw_target:
            break

    clustered = _cluster_candidate_entries(stage_a_entries)
    ranked_stage_b = sorted(
        clustered,
        key=lambda entry: (
            -_document_candidate_rank(entry, consistency=_candidate_consistency_boost(entry, consistency_features)),
            -len(set(entry.get("source_families") or [])),
            -len(set(entry.get("sections") or [])),
            -int(entry.get("count") or 0),
            -len(str(entry.get("text") or "")),
            str(entry.get("text") or "").lower(),
        ),
    )
    shortlist: List[str] = []
    seen_short = set()
    for entry in ranked_stage_b:
        text = str(entry.get("text") or "").strip()
        key = _norm_key(text)
        if not text or not key or key in seen_short:
            continue
        seen_short.add(key)
        shortlist.append(text)
        if len(shortlist) >= shortlist_target:
            break
    return {
        "raw_candidates": stage_a_texts,
        "shortlist": shortlist,
    }


def _build_document_candidates(title: str, md_text: str, equations: List[str], *, max_items: int) -> List[str]:
    return list(_build_document_candidate_bundle(title, md_text, equations, shortlist_items=max_items).get("shortlist") or [])


def _merge_dedup(items: List[str], max_items: int) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        v = str(x or "").strip()
        key = v.lower()
        if not v or key in seen:
            continue
        seen.add(key)
        out.append(v)
        if len(out) >= max_items:
            break
    return out


def _equation_is_publishable(eq: str) -> bool:
    clean = _clean_ocr_artifacts(eq)
    if not clean:
        return False
    if _has_ocr_debris(clean) or _has_unmatched_punctuation(clean):
        return False
    low = _fold_text(clean).lower()
    if re.match(r"^\*+\s*(?:example|exercise|find|show|prove|deduce|derive)\b", low):
        return False
    if re.match(r"^(?:example|exercise|find|show|prove|deduce|derive|hence|let|suppose)\b", low):
        return False
    if re.search(r"\b(?:find|show|prove|deduce|derive|represent the function|hence derive)\b", low):
        return False
    if _looks_like_equation_prose(clean):
        return False
    if _equation_quality(clean) < 0.50:
        return False
    has_math_signal = _has_symbolic_math_signal(clean)
    if not has_math_signal:
        return False
    if not _has_strong_equation_signal(clean):
        return False
    if len(re.findall(LATIN_WORD_RE, clean)) < 1 and not re.search(r"\d", clean):
        return False
    return True


def _assess_publish_quality(rows: List[Dict[str, Any]], *, min_concepts: int) -> Dict[str, Any]:
    accepted_names: List[str] = []
    procedural_hits: List[str] = []
    symbolic_name_hits: List[str] = []
    ocr_hits: List[str] = []
    generic_why_hits: List[str] = []
    bad_equations: List[str] = []
    good_equation_count = 0
    total_equation_count = 0

    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        accepted_names.append(name)
        if _looks_procedural_concept(name):
            procedural_hits.append(name)
        if _looks_symbolic_math_concept(name):
            symbolic_name_hits.append(name)
        if _has_ocr_debris(name) or _has_unmatched_punctuation(name):
            ocr_hits.append(f"name:{name}")

        why = str(row.get("why") or "").strip()
        if _is_generic_why(why, concept_name=name):
            generic_why_hits.append(name)
        if why and (_has_ocr_debris(why) or _has_unmatched_punctuation(why)):
            ocr_hits.append(f"why:{name}")

        seen_eq = set()
        eq_values = list(row.get("key_equations") or []) + list(row.get("canonical_equations") or [])
        for eq in eq_values:
            clean_eq = _clean_ocr_artifacts(str(eq or "")).strip()
            if not clean_eq:
                continue
            eq_key = _norm_key(clean_eq)
            if not eq_key or eq_key in seen_eq:
                continue
            seen_eq.add(eq_key)
            total_equation_count += 1
            if _equation_is_publishable(clean_eq):
                good_equation_count += 1
            else:
                bad_equations.append(clean_eq)
            if _has_ocr_debris(clean_eq) or _has_unmatched_punctuation(clean_eq):
                ocr_hits.append(f"eq:{clean_eq}")

    accepted_concepts = len(accepted_names)
    generic_limit = max(1, int(math.ceil(accepted_concepts * 0.20))) if accepted_concepts > 0 else 0
    bad_equation_count = len(bad_equations)
    invalid_equation_rate = (
        float(bad_equation_count) / float(total_equation_count)
        if total_equation_count > 0
        else 0.0
    )

    reasons: List[str] = []
    if accepted_concepts < int(max(1, min_concepts)):
        reasons.append(f"accepted_concepts_too_low:{accepted_concepts}<{int(max(1, min_concepts))}")
    if procedural_hits:
        reasons.append(f"procedural_concepts_present:{len(procedural_hits)}")
    if symbolic_name_hits:
        reasons.append(f"symbolic_concepts_present:{len(symbolic_name_hits)}")
    if ocr_hits:
        reasons.append(f"ocr_debris_present:{len(ocr_hits)}")
    if len(generic_why_hits) > generic_limit:
        reasons.append(f"generic_why_rate_too_high:{len(generic_why_hits)}/{accepted_concepts}")
    if total_equation_count > 0 and bad_equation_count > max(2, int(math.ceil(total_equation_count * 0.35))):
        reasons.append(f"bad_equation_rate_too_high:{bad_equation_count}/{total_equation_count}")

    return {
        "publish_ok": not reasons,
        "min_concepts_required": int(max(1, min_concepts)),
        "accepted_concepts": accepted_concepts,
        "procedural_concept_count": len(procedural_hits),
        "procedural_concept_examples": _merge_dedup(procedural_hits, max_items=8),
        "symbolic_concept_count": len(symbolic_name_hits),
        "symbolic_concept_examples": _merge_dedup(symbolic_name_hits, max_items=8),
        "ocr_debris_count": len(ocr_hits),
        "ocr_debris_examples": _merge_dedup(ocr_hits, max_items=8),
        "generic_why_count": len(generic_why_hits),
        "generic_why_examples": _merge_dedup(generic_why_hits, max_items=8),
        "total_equation_count": total_equation_count,
        "good_equation_count": good_equation_count,
        "bad_equation_count": bad_equation_count,
        "bad_equation_examples": _merge_dedup(bad_equations, max_items=8),
        "invalid_equation_rate": invalid_equation_rate,
        "reasons": reasons,
    }


def _build_artifact_quality_block(
    rows: List[Dict[str, Any]],
    *,
    total_candidate_count: int,
    publish_ok: bool,
) -> Dict[str, Any]:
    accepted_concepts = 0
    generic_why_count = 0
    noisy_rows = 0
    eq_scores: List[float] = []

    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        accepted_concepts += 1
        why = str(row.get("why") or "").strip()
        row_noisy = False
        if _is_generic_why(why, concept_name=name):
            generic_why_count += 1
        if _has_ocr_debris(name) or _has_unmatched_punctuation(name):
            row_noisy = True
        if why and (_has_ocr_debris(why) or _has_unmatched_punctuation(why)):
            row_noisy = True
        evidence_values = list(row.get("evidence_snippets") or [])
        eq_values = list(row.get("key_equations") or []) + list(row.get("canonical_equations") or [])
        seen_eq = set()
        for eq in eq_values:
            clean_eq = _clean_ocr_artifacts(str(eq or "")).strip()
            if not clean_eq:
                continue
            eq_key = _norm_key(clean_eq)
            if not eq_key or eq_key in seen_eq:
                continue
            seen_eq.add(eq_key)
            eq_scores.append(float(_equation_quality(clean_eq)))
            if _has_ocr_debris(clean_eq) or _has_unmatched_punctuation(clean_eq):
                row_noisy = True
        for snippet in evidence_values:
            clean_snippet = _clean_ocr_artifacts(str(snippet or "")).strip()
            if clean_snippet and (_has_ocr_debris(clean_snippet) or _has_unmatched_punctuation(clean_snippet)):
                row_noisy = True
                break
        if row_noisy:
            noisy_rows += 1

    generic_why_rate = (
        float(generic_why_count) / float(accepted_concepts)
        if accepted_concepts > 0
        else 0.0
    )
    ocr_noise_rate = (
        float(noisy_rows) / float(accepted_concepts)
        if accepted_concepts > 0
        else 0.0
    )
    equation_quality_mean = (
        float(sum(eq_scores) / len(eq_scores))
        if eq_scores
        else 0.0
    )
    rejected_candidates = max(0, int(total_candidate_count) - int(accepted_concepts))
    return {
        "accepted_concepts": int(accepted_concepts),
        "rejected_candidates": int(rejected_candidates),
        "generic_why_rate": float(generic_why_rate),
        "ocr_noise_rate": float(ocr_noise_rate),
        "equation_quality_mean": float(equation_quality_mean),
        "publish_ok": bool(publish_ok),
    }


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw, flags=re.IGNORECASE)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _assign_equations_heuristic(core: List[Dict[str, Any]], equations: List[str], k_per_concept: int = 3) -> List[Dict[str, Any]]:
    if not core:
        return []
    tokens = []
    for row in core:
        toks = {_fold_text(tok).lower() for tok in _find_latin_tokens(str(row.get("name") or "")) if len(_fold_text(tok)) >= 3}
        tokens.append(toks)
    eq_index: List[Dict[str, Any]] = []
    per_concept: Dict[int, List[str]] = {i: [] for i in range(len(core))}
    for eq in equations:
        e_toks = {_fold_text(tok).lower() for tok in _find_latin_tokens(eq) if len(_fold_text(tok)) >= 3}
        best_i = 0
        best_s = -1
        for i, c_toks in enumerate(tokens):
            score = len(e_toks & c_toks)
            if score > best_s:
                best_s = score
                best_i = i
        if len(per_concept[best_i]) < k_per_concept:
            per_concept[best_i].append(eq)
        eq_index.append(
            {
                "equation": eq,
                "concept": str(core[best_i].get("name") or ""),
                "importance": max(1, min(5, 2 + int(best_s))),
                "why": "heuristic token overlap",
            }
        )
    for i, eqs in per_concept.items():
        core[i]["key_equations"] = list(eqs)
    return eq_index


def _support_score(name: str, phrase: str) -> float:
    n = _normalize_candidate_phrase(name)
    p = _normalize_candidate_phrase(phrase)
    if not n or not p:
        return 0.0
    if _norm_key(n) == _norm_key(p):
        return 1.0
    if _is_clean_acronym(n) and _norm_key(n) == _norm_key(p):
        return 1.0
    nt = {t.lower() for t in _meaningful_alpha_tokens(n)}
    pt = {t.lower() for t in _meaningful_alpha_tokens(p)}
    if not nt or not pt:
        return 0.0
    inter = len(nt & pt)
    if inter <= 0:
        return 0.0
    score = float(inter) / float(max(1, len(nt)))
    if n.lower() in p.lower() or p.lower() in n.lower():
        score += 0.15
    return min(1.0, score)


def _best_support_phrase(name: str, phrases: List[str]) -> Tuple[str, float]:
    best_phrase = ""
    best_score = 0.0
    for phrase in list(phrases or []):
        score = _support_score(name, phrase)
        if score > best_score:
            best_phrase = str(phrase or "")
            best_score = float(score)
    return best_phrase, best_score


def _snippet_is_grounded(snippet: str, *, concept_name: str = "") -> bool:
    clean = _clean_ocr_artifacts(snippet).strip()
    if not clean:
        return False
    if _looks_like_caption_or_frontmatter(clean):
        return False
    if _has_ocr_debris(clean) or _has_unmatched_punctuation(clean):
        return False
    if _is_generic_why(clean, concept_name=concept_name):
        return False
    meaningful = _meaningful_alpha_tokens(clean)
    if len(clean) < 40 or len(meaningful) < 6:
        return False
    return True


def _supporting_evidence_snippets(
    name: str,
    snippets: List[str],
    *,
    max_items: int = 3,
) -> List[str]:
    scored: List[Tuple[str, float]] = []
    for snippet in list(snippets or []):
        clean = _clean_ocr_artifacts(snippet).strip()
        if not _snippet_is_grounded(clean, concept_name=name):
            continue
        score = _support_score(name, clean)
        if score < 0.78:
            continue
        if _why_is_specific_and_useful(clean, concept_name=name):
            score += 0.15
        if _norm_key(name) and _norm_key(name) in _norm_key(clean):
            score += 0.10
        scored.append((clean, score))
    ranked = sorted(scored, key=lambda row: (-float(row[1]), -len(row[0]), row[0].lower()))
    out: List[str] = []
    seen = set()
    for text, _score in ranked:
        key = _norm_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max(1, int(max_items)):
            break
    return out


def _has_grounded_bundle(
    why: str,
    *,
    concept_name: str,
    publishable_eqs: List[str],
    evidence_snippets: List[str],
) -> bool:
    return _why_is_specific_and_useful(why, concept_name=concept_name) and (
        bool(publishable_eqs) or len(evidence_snippets) >= 1
    )


def _singularize_token(token: str) -> str:
    low = str(token or "").strip().lower()
    if len(low) <= 3:
        return low
    if low.endswith("sis") or low.endswith("ics"):
        return low
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if re.search(r"(sses|xes|zes|ches|shes)$", low):
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def _normalized_title_key(text: str) -> str:
    cand = _normalize_candidate_phrase(text)
    if not cand:
        return ""
    if _is_clean_acronym(cand):
        return _norm_key(cand)
    toks = [_singularize_token(_fold_text(tok).lower()) for tok in _meaningful_alpha_tokens(cand)]
    toks = [tok for tok in toks if tok and tok not in STOPWORDS]
    if not toks:
        return _norm_key(cand)
    return "".join(toks[:8])


def _acronym_forms(text: str) -> List[str]:
    raw = _normalize_candidate_phrase(text)
    if not raw:
        return []
    out: List[str] = []
    compact = re.sub(r"[^A-Za-z0-9]", "", _fold_text(raw))
    if _is_clean_acronym(raw):
        out.append(compact.upper())
    toks = _meaningful_alpha_tokens(raw)
    if len(toks) >= 2:
        ac = "".join(tok[0].upper() for tok in toks if tok)
        if 2 <= len(ac) <= 8:
            out.append(ac)
    uniq: List[str] = []
    for val in out:
        if val and val not in uniq:
            uniq.append(val)
    return uniq


def _equation_signature(eq: str) -> str:
    clean = _clean_ocr_artifacts(eq)
    if not clean or not _equation_is_publishable(clean):
        return ""
    return _norm_key(clean)


def _row_equation_signatures(row: Dict[str, Any]) -> set[str]:
    sigs: set[str] = set()
    for eq in list(row.get("key_equations") or []) + list(row.get("canonical_equations") or []):
        sig = _equation_signature(str(eq or ""))
        if sig:
            sigs.add(sig)
    return sigs


def _canonical_name_score(name: str) -> Tuple[float, int, int, str]:
    clean = _normalize_candidate_phrase(name)
    meaningful = _meaningful_alpha_tokens(clean)
    alpha_tokens = _find_latin_tokens(clean)
    connector_count = sum(1 for tok in alpha_tokens if _fold_text(tok).lower() in PHRASE_CONNECTORS)
    clean_low = _fold_text(clean).lower()
    has_attached_article = bool(re.search(r"\b(?:of|for|in|with|to|from|de|des|du|pour|avec)\s+(?:the|a|an|le|la|les|un|une)\b", clean_low))
    score = 0.0
    if not _is_clean_acronym(clean):
        score += 3.0
    if 2 <= len(meaningful) <= 4:
        score += 3.0
    elif 5 <= len(meaningful) <= 6:
        score += 1.8
    elif len(meaningful) == 1:
        score += 0.8
    if any(_fold_text(tok).lower() in TECHNICAL_HEADWORDS for tok in meaningful):
        score += 1.2
    if meaningful and _fold_text(meaningful[0]).lower() in TECHNICAL_HEADWORDS:
        score += 0.7
    if connector_count == 0:
        score += 1.0
    elif connector_count == 1:
        score += 0.2
    else:
        score -= 0.6 * float(connector_count - 1)
    if has_attached_article:
        score -= 0.8
    if _looks_procedural_concept(clean):
        score -= 4.0
    if _looks_fragmentary_candidate(clean) or _looks_like_caption_or_frontmatter(clean):
        score -= 5.0
    if len(clean) <= 28:
        score += 1.4
    elif len(clean) <= 40:
        score += 0.8
    elif len(clean) <= 56:
        score += 0.1
    else:
        score -= 0.8
    return (score, -abs(len(meaningful) - 2), -len(clean), clean.lower())


def _pick_canonical_alias(values: List[str], *, fallback: str = "") -> str:
    candidates: List[str] = []
    for value in list(values or []) + [fallback]:
        clean = _normalize_candidate_phrase(value)
        if not clean:
            continue
        if _looks_fragmentary_candidate(clean) or _looks_like_caption_or_frontmatter(clean):
            continue
        candidates.append(clean)
    if not candidates:
        return _normalize_candidate_phrase(fallback)
    return max(candidates, key=_canonical_name_score)


def _merge_unique_texts(values: List[str], *, max_items: int) -> List[str]:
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


def _pick_better_why(current: str, candidate: str, *, concept_name: str) -> str:
    cur = _clean_ocr_artifacts(current).strip()
    cand = _clean_ocr_artifacts(candidate).strip()
    cur_ok = _why_is_specific_and_useful(cur, concept_name=concept_name)
    cand_ok = _why_is_specific_and_useful(cand, concept_name=concept_name)
    if cand_ok and not cur_ok:
        return cand
    if cur_ok and not cand_ok:
        return cur
    if cand_ok and cur_ok and len(cand) > len(cur):
        return cand
    return cur or cand


def _cluster_match_fields(values: List[str]) -> Tuple[set[str], set[str], set[str]]:
    norm_keys: set[str] = set()
    title_keys: set[str] = set()
    acronyms: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        nkey = _norm_key(text)
        tkey = _normalized_title_key(text)
        if nkey:
            norm_keys.add(nkey)
        if tkey:
            title_keys.add(tkey)
        for acr in _acronym_forms(text):
            acronyms.add(acr)
    return norm_keys, title_keys, acronyms


def _rows_match_for_canonicalization(cluster: Dict[str, Any], row: Dict[str, Any]) -> bool:
    cluster_values = list(cluster.get("aliases") or []) + [str(cluster.get("name") or "")]
    row_values = list(row.get("aliases") or []) + [str(row.get("name") or "")]
    c_norm, c_title, c_acr = _cluster_match_fields(cluster_values)
    r_norm, r_title, r_acr = _cluster_match_fields(row_values)
    if (c_title & r_title) or (c_norm & r_norm):
        return True
    if (c_acr & r_acr) or (c_acr & {x.upper() for x in r_norm if 2 <= len(x) <= 8}) or (r_acr & {x.upper() for x in c_norm if 2 <= len(x) <= 8}):
        return True
    for cluster_text in cluster_values:
        for row_text in row_values:
            if _candidate_text_similarity(cluster_text, row_text) >= 0.80:
                return True
    return False


def _canonicalize_merged_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, Any]]:
    ordered = sorted(
        [dict(row) for row in list(rows or []) if isinstance(row, dict)],
        key=lambda row: (int(row.get("priority_rank", 9999) or 9999), str(row.get("name") or "").lower()),
    )
    clusters: List[Dict[str, Any]] = []
    alias_to_canonical: Dict[str, str] = {}

    for row in ordered:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        if _looks_fragmentary_candidate(name) or _looks_like_caption_or_frontmatter(name):
            continue
        row_aliases = _merge_unique_texts(
            [
                alias
                for alias in list(row.get("aliases") or []) + [name]
                if str(alias or "").strip()
                and not _looks_fragmentary_candidate(str(alias or ""))
                and not _looks_like_caption_or_frontmatter(str(alias or ""))
            ],
            max_items=12,
        )
        row["aliases"] = row_aliases
        target: Optional[Dict[str, Any]] = None
        for cluster in clusters:
            if _rows_match_for_canonicalization(cluster, row):
                target = cluster
                break
        if target is None:
            new_row = dict(row)
            new_row["aliases"] = row_aliases
            new_row["docs"] = _merge_unique_texts([str(new_row.get("doc") or "")], max_items=8)
            new_row["_eq_sigs"] = _row_equation_signatures(new_row)
            clusters.append(new_row)
            continue

        target["priority_rank"] = min(int(target.get("priority_rank") or 9999), int(row.get("priority_rank") or 9999))
        target["aliases"] = _merge_unique_texts(list(target.get("aliases") or []) + row_aliases, max_items=16)
        target["docs"] = _merge_unique_texts(list(target.get("docs") or []) + [str(row.get("doc") or "")], max_items=12)
        target["prerequisites"] = _merge_unique_texts(
            list(target.get("prerequisites") or []) + list(row.get("prerequisites") or []),
            max_items=12,
        )
        target["key_equations"] = _merge_unique_texts(
            list(target.get("key_equations") or []) + list(row.get("key_equations") or []),
            max_items=8,
        )
        target["canonical_equations"] = _merge_unique_texts(
            list(target.get("canonical_equations") or []) + list(row.get("canonical_equations") or []),
            max_items=8,
        )
        target["evidence_snippets"] = _merge_unique_texts(
            list(target.get("evidence_snippets") or []) + list(row.get("evidence_snippets") or []),
            max_items=6,
        )
        target["why"] = _pick_better_why(str(target.get("why") or ""), str(row.get("why") or ""), concept_name=str(target.get("name") or name))
        if _canonical_name_score(name) > _canonical_name_score(str(target.get("name") or "")):
            target["name"] = name
            if str(row.get("concept_id") or "").strip():
                target["concept_id"] = str(row.get("concept_id") or "").strip()
        target["name"] = _pick_canonical_alias(list(target.get("aliases") or []), fallback=str(target.get("name") or name))
        bloom_cur = str(target.get("bloom_start") or "understand").strip().lower()
        bloom_new = str(row.get("bloom_start") or "understand").strip().lower()
        if BLOOM_ORDER.get(bloom_new, 99) < BLOOM_ORDER.get(bloom_cur, 99):
            target["bloom_start"] = bloom_new
        target["_eq_sigs"] = set(target.get("_eq_sigs") or set()) | _row_equation_signatures(row)

    for cluster in clusters:
        canonical_name = _pick_canonical_alias(list(cluster.get("aliases") or []), fallback=str(cluster.get("name") or ""))
        if not canonical_name:
            continue
        if _looks_fragmentary_candidate(canonical_name) or _looks_like_caption_or_frontmatter(canonical_name):
            continue
        cluster["name"] = canonical_name
        aliases = _merge_unique_texts(list(cluster.get("aliases") or []) + [canonical_name], max_items=16)
        cluster["aliases"] = aliases
        for alias in aliases:
            alias_to_canonical[alias] = canonical_name
            nkey = _norm_key(alias)
            tkey = _normalized_title_key(alias)
            if nkey:
                alias_to_canonical[nkey] = canonical_name
            if tkey:
                alias_to_canonical[tkey] = canonical_name
            for acr in _acronym_forms(alias):
                alias_to_canonical[acr] = canonical_name

    canonical_rows: List[Dict[str, Any]] = []
    for cluster in clusters:
        canonical_name = _pick_canonical_alias(list(cluster.get("aliases") or []), fallback=str(cluster.get("name") or ""))
        if not canonical_name:
            continue
        if _looks_fragmentary_candidate(canonical_name) or _looks_like_caption_or_frontmatter(canonical_name):
            continue
        cluster["name"] = canonical_name
        aliases = _merge_unique_texts(list(cluster.get("aliases") or []) + [canonical_name], max_items=16)
        prereqs: List[str] = []
        seen_pr = set()
        for prereq in list(cluster.get("prerequisites") or []):
            ps = str(prereq or "").strip()
            if not ps:
                continue
            mapped = (
                alias_to_canonical.get(ps)
                or alias_to_canonical.get(_normalized_title_key(ps))
                or alias_to_canonical.get(_norm_key(ps))
                or alias_to_canonical.get(re.sub(r"[^A-Za-z0-9]", "", _fold_text(ps)).upper())
                or ps
            )
            mapped = str(mapped or "").strip()
            mkey = _norm_key(mapped)
            if not mapped or mapped == canonical_name or not mkey or mkey in seen_pr:
                continue
            seen_pr.add(mkey)
            prereqs.append(mapped)

        final_row = {k: v for k, v in cluster.items() if not str(k).startswith("_")}
        final_row["aliases"] = aliases
        final_row["docs"] = _merge_unique_texts(list(cluster.get("docs") or []), max_items=12)
        final_row["prerequisites"] = prereqs[:8]
        canonical_rows.append(final_row)

    canonical_rows.sort(key=lambda row: (int(row.get("priority_rank", 9999) or 9999), str(row.get("name") or "").lower()))
    summary = {
        "before_count": len(ordered),
        "after_count": len(canonical_rows),
        "merged_count": max(0, len(ordered) - len(canonical_rows)),
    }
    return canonical_rows, alias_to_canonical, summary


def _why_is_specific_and_useful(why: str, *, concept_name: str = "") -> bool:
    clean = _clean_ocr_artifacts(why).strip()
    if not clean:
        return False
    if _looks_like_caption_or_frontmatter(clean):
        return False
    if clean.startswith("$$") or clean.endswith("$$"):
        return False
    if _is_generic_why(clean, concept_name=concept_name):
        return False
    if _has_ocr_debris(clean) or _has_unmatched_punctuation(clean):
        return False
    low = _fold_text(clean).lower()
    if re.match(r"^\*+\s*(?:example|exercise|find|show|prove|deduce|derive)\b", low):
        return False
    if re.match(r"^(?:example|exercise|find|show|prove|deduce|derive|hence|let|suppose)\b", low):
        return False
    if re.search(r"\b(?:find the|show that|prove that|deduce that|hence derive|evaluate the)\b", low):
        return False
    meaningful = _meaningful_alpha_tokens(clean)
    if len(" ".join(meaningful)) < 18 or len(meaningful) < 5:
        return False
    pedagogy_hit = bool(
        re.search(r"\b(explain|interpret|apply|analyze|analyse|predict|derive|compare|distinguish|reason|connect|appliquer|comparer|deriver|expliquer|interpreter|predire|raisonner)\b", low)
    )
    technical_hit = any(_fold_text(tok).lower() in TECHNICAL_HEADWORDS for tok in meaningful)
    definitional_hit = bool(
        re.search(
            r"\b(is|are|means|denotes|represents|describes|refers to|called|defined as|useful|captures|models|extends|repeats|periodic|orthogonal|coefficient|series|transform|function|distribution|kernel|method|theorem|lemma|property|approximation)\b",
            low,
        )
    )
    if _has_strong_equation_signal(clean) and not definitional_hit:
        return False
    return bool(pedagogy_hit or technical_hit or definitional_hit)


def _repair_verified_why(
    name: str,
    *,
    why: str,
    publishable_eqs: List[str],
    title: str,
    support_phrase: str,
    support_score: float,
    support_snippets: List[str],
) -> str:
    clean_why = _clean_ocr_artifacts(why).strip()
    if _has_grounded_bundle(
        clean_why,
        concept_name=name,
        publishable_eqs=publishable_eqs,
        evidence_snippets=support_snippets,
    ):
        return clean_why[:260]
    if support_snippets:
        snippet = max(support_snippets, key=lambda text: _support_score(name, text))
        snippet_score = _support_score(name, snippet)
        if snippet_score >= 0.82 and _why_is_specific_and_useful(snippet, concept_name=name):
            return snippet[:260]
    return ""


def _verify_and_repair_core_rows(
    rows: List[Dict[str, Any]],
    *,
    title: str,
    candidates: Optional[List[str]],
    equations: Optional[List[str]],
    support_snippets: Optional[List[str]],
    max_items: int,
) -> List[Dict[str, Any]]:
    support_pool = _merge_dedup(
        [str(x).strip() for x in list(candidates or []) if str(x).strip()],
        max_items=max(64, max_items * 6),
    )
    eq_pool = [str(x).strip() for x in list(equations or []) if str(x).strip()]
    snippet_pool = [str(x).strip() for x in list(support_snippets or []) if str(x).strip()]
    provisional = sorted(
        [dict(r) for r in list(rows or []) if isinstance(r, dict)],
        key=lambda row: (int(row.get("priority_rank", 9999) or 9999), str(row.get("name") or "").lower()),
    )
    rank_by_name: Dict[str, int] = {}
    for idx, row in enumerate(provisional, start=1):
        key = _norm_key(str(row.get("name") or ""))
        if key and key not in rank_by_name:
            rank_by_name[key] = idx

    verified: List[Dict[str, Any]] = []
    verified_keys = set()
    for row in provisional:
        name = str(row.get("name") or "").strip()
        if not name or _is_noise_concept(name) or _looks_procedural_concept(name):
            continue
        if _candidate_phrase_score(name, source="heading") is None and not _is_clean_acronym(name):
            support_phrase, support_score = _best_support_phrase(name, support_pool)
            if support_score < 0.78:
                continue
        else:
            support_phrase, support_score = _best_support_phrase(name, support_pool)

        key_eq = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
        publishable_eqs = [eq for eq in key_eq if _equation_is_publishable(eq)]
        if not publishable_eqs:
            name_tokens = {t.lower() for t in _meaningful_alpha_tokens(name)}
            if name_tokens:
                for eq in eq_pool:
                    if not _equation_is_publishable(eq):
                        continue
                    eq_tokens = {t.lower() for t in _meaningful_alpha_tokens(eq)}
                    if name_tokens & eq_tokens:
                        publishable_eqs.append(eq)
                    if len(publishable_eqs) >= 2:
                        break

        evidence_snippets = _supporting_evidence_snippets(name, snippet_pool, max_items=3)
        strong_snippet_support = any(
            _why_is_specific_and_useful(snippet, concept_name=name)
            for snippet in evidence_snippets
        )
        if not publishable_eqs and len(evidence_snippets) < 2 and not strong_snippet_support:
            continue

        why = _repair_verified_why(
            name,
            why=str(row.get("why") or ""),
            publishable_eqs=publishable_eqs,
            title=title,
            support_phrase=support_phrase,
            support_score=support_score,
            support_snippets=evidence_snippets,
        )
        if not _has_grounded_bundle(
            why,
            concept_name=name,
            publishable_eqs=publishable_eqs,
            evidence_snippets=evidence_snippets,
        ):
            continue

        prereq_clean: List[str] = []
        raw_prereqs = list(row.get("prerequisites") or [])
        self_key = _norm_key(name)
        self_rank = int(rank_by_name.get(self_key, len(rank_by_name) + 1))
        for p in raw_prereqs:
            ps = str(p or "").strip()
            if not ps or _is_noise_concept(ps) or _looks_procedural_concept(ps):
                continue
            pkey = _norm_key(ps)
            if not pkey or pkey == self_key:
                continue
            known_rank = rank_by_name.get(pkey)
            if known_rank is not None:
                if int(known_rank) >= int(self_rank):
                    continue
            else:
                _sp, pscore = _best_support_phrase(ps, support_pool)
                if pscore < 0.82:
                    continue
            if pkey in {_norm_key(x) for x in prereq_clean}:
                continue
            prereq_clean.append(ps)
            if len(prereq_clean) >= 6:
                break

        if self_key in verified_keys:
            continue
        verified_keys.add(self_key)
        verified.append(
            {
                "name": name,
                "priority_rank": int(row.get("priority_rank") or len(verified) + 1),
                "why": why,
                "prerequisites": prereq_clean,
                "bloom_start": str(row.get("bloom_start") or "understand"),
                "key_equations": publishable_eqs[:6],
                "evidence_snippets": evidence_snippets[:4],
            }
        )
        if len(verified) >= max_items:
            break
    return verified


def _coerce_text_list(raw: Any, *, max_items: int = 8, min_len: int = 1) -> List[str]:
    out: List[str] = []
    seen = set()
    if not isinstance(raw, list):
        return out
    for item in raw:
        text = _clean_ocr_artifacts(str(item or "")).strip()
        if len(text) < max(0, int(min_len)):
            continue
        key = _norm_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max(1, int(max_items)):
            break
    return out


def _sanitize_graph_payload(raw_graph: Any, core_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(raw_graph, dict):
        return {"nodes": [], "edges": []}

    core_names = [str(row.get("name") or "").strip() for row in list(core_rows or []) if str(row.get("name") or "").strip()]
    if not core_names:
        return {"nodes": [], "edges": []}

    name_lookup: Dict[str, str] = {}
    for name in core_names:
        name_lookup[_norm_key(name)] = name
        name_lookup[_normalized_title_key(name)] = name
        for acr in _acronym_forms(name):
            name_lookup[acr] = name

    def _resolve_name(value: Any) -> str:
        raw_name = str(value or "").strip()
        if not raw_name:
            return ""
        key = _norm_key(raw_name)
        tkey = _normalized_title_key(raw_name)
        acr = re.sub(r"[^A-Za-z0-9]", "", _fold_text(raw_name)).upper()
        return (
            name_lookup.get(key)
            or name_lookup.get(tkey)
            or name_lookup.get(acr)
            or raw_name
        )

    nodes_raw = raw_graph.get("nodes")
    edges_raw = raw_graph.get("edges")
    nodes_by_name: Dict[str, Dict[str, Any]] = {}
    for name in core_names:
        nodes_by_name[name] = {
            "name": name,
            "role": "supporting",
            "importance": 3,
        }

    if isinstance(nodes_raw, list):
        for row in nodes_raw:
            if not isinstance(row, dict):
                continue
            name = _resolve_name(row.get("name") or row.get("id") or row.get("concept"))
            if not name:
                continue
            try:
                importance = int(row.get("importance") or 3)
            except Exception:
                importance = 3
            importance = max(1, min(5, importance))
            role = str(row.get("role") or "supporting").strip().lower() or "supporting"
            if role not in {"core", "supporting", "advanced", "bridge"}:
                role = "supporting"
            node = nodes_by_name.setdefault(name, {"name": name, "role": role, "importance": importance})
            node["importance"] = max(int(node.get("importance") or 1), importance)
            if role == "core" or str(node.get("role") or "") != "core":
                node["role"] = role

    cleaned_edges: List[Dict[str, Any]] = []
    edge_seen = set()
    if isinstance(edges_raw, list):
        for row in edges_raw:
            if not isinstance(row, dict):
                continue
            source = _resolve_name(row.get("source") or row.get("from") or row.get("u"))
            target = _resolve_name(row.get("target") or row.get("to") or row.get("v"))
            if not source or not target or source == target:
                continue
            relation = str(row.get("relation") or row.get("type") or "related_to").strip().lower() or "related_to"
            why = str(row.get("why") or row.get("rationale") or "").strip()[:220]
            try:
                strength = int(row.get("strength") or row.get("weight") or 3)
            except Exception:
                strength = 3
            strength = max(1, min(5, strength))
            edge_key = f"{_norm_key(source)}::{_norm_key(target)}::{relation}"
            if edge_key in edge_seen:
                continue
            edge_seen.add(edge_key)
            cleaned_edges.append(
                {
                    "source": source,
                    "target": target,
                    "relation": relation,
                    "strength": strength,
                    "why": why,
                }
            )
            nodes_by_name.setdefault(source, {"name": source, "role": "supporting", "importance": 3})
            nodes_by_name.setdefault(target, {"name": target, "role": "supporting", "importance": 3})

    nodes_out = sorted(nodes_by_name.values(), key=lambda row: (-int(row.get("importance") or 0), str(row.get("name") or "").lower()))
    return {"nodes": nodes_out, "edges": cleaned_edges}


def _sanitize_core_payload(
    payload: Dict[str, Any],
    max_items: int,
    *,
    title: str = "",
    candidates: Optional[List[str]] = None,
    equations: Optional[List[str]] = None,
    support_snippets: Optional[List[str]] = None,
    allow_heuristics: bool = False,
) -> Optional[Dict[str, Any]]:
    rows = payload.get("core_concepts")
    if not isinstance(rows, list):
        rows = payload.get("concepts")
    if not isinstance(rows, list):
        return None

    provisional: List[Dict[str, Any]] = []
    seen_names = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _normalize_candidate_phrase(str(row.get("name") or row.get("title") or row.get("concept") or ""))
        if not name:
            continue
        nkey = _norm_key(name)
        if not nkey or nkey in seen_names or _is_noise_concept(name):
            continue
        seen_names.add(nkey)
        try:
            rank = int(row.get("priority_rank") or 0)
        except Exception:
            rank = 0
        if rank <= 0:
            rank = len(provisional) + 1

        bloom = str(row.get("bloom_start") or "understand").strip().lower()
        if bloom not in ALLOWED_BLOOM:
            bloom = "understand"

        prereq_raw = row.get("prerequisites")
        if not isinstance(prereq_raw, list):
            prereq_raw = row.get("prereqs")
        prereq = [
            p for p in _coerce_text_list(prereq_raw, max_items=12, min_len=2)
            if _norm_key(p) != nkey and not _is_noise_concept(p)
        ]

        related_raw = row.get("related_concepts")
        if not isinstance(related_raw, list):
            related_raw = row.get("relations")
        related = [
            p for p in _coerce_text_list(related_raw, max_items=12, min_len=2)
            if _norm_key(p) != nkey and not _is_noise_concept(p)
        ]

        eq_raw = row.get("key_equations")
        if not isinstance(eq_raw, list):
            eq_raw = row.get("equations")
        key_eq: List[str] = []
        for eq in _coerce_text_list(eq_raw, max_items=8, min_len=3):
            if _equation_is_publishable(eq):
                key_eq.append(eq)

        why = str(row.get("why") or row.get("description") or row.get("rationale") or "").strip()[:400]
        evidence_snippets = _coerce_text_list(row.get("evidence_snippets"), max_items=6, min_len=24)

        provisional.append(
            {
                "name": name,
                "priority_rank": rank,
                "why": why,
                "prerequisites": prereq[:8],
                "related_concepts": related[:8],
                "bloom_start": bloom,
                "key_equations": key_eq[:6],
                "evidence_snippets": evidence_snippets[:4],
                "teaching_objectives": _coerce_text_list(row.get("teaching_objectives"), max_items=6, min_len=8),
                "common_misconceptions": _coerce_text_list(row.get("common_misconceptions"), max_items=6, min_len=8),
                "diagnostic_questions": _coerce_text_list(row.get("diagnostic_questions"), max_items=6, min_len=8),
                "coaching_prompts": _coerce_text_list(row.get("coaching_prompts"), max_items=6, min_len=8),
                "transfer_examples": _coerce_text_list(row.get("transfer_examples"), max_items=6, min_len=8),
                "difficulty_signals": _coerce_text_list(row.get("difficulty_signals"), max_items=6, min_len=6),
            }
        )

    if not provisional:
        return None

    if allow_heuristics:
        provisional_names = {_norm_key(str(row.get("name") or "")) for row in provisional if str(row.get("name") or "").strip()}
        for seed in _candidate_seed_rows(candidates, limit=max(max_items * 3, 36)):
            seed_key = _norm_key(str(seed.get("name") or ""))
            if not seed_key or seed_key in provisional_names:
                continue
            provisional.append(dict(seed))
            provisional_names.add(seed_key)
        core = _verify_and_repair_core_rows(
            provisional,
            title=title,
            candidates=candidates,
            equations=equations,
            support_snippets=support_snippets,
            max_items=max_items,
        )
        if not core:
            return None
        core.sort(key=lambda x: (int(x.get("priority_rank", 9999)), str(x.get("name", "")).lower()))
        for i, row in enumerate(core, start=1):
            row["priority_rank"] = i
    else:
        core = sorted(
            provisional,
            key=lambda row: (int(row.get("priority_rank") or 9999), str(row.get("name") or "").lower()),
        )[: max_items]
        for i, row in enumerate(core, start=1):
            row["priority_rank"] = i
            if not row.get("why"):
                row["why"] = f"Core concept in '{title}' that supports downstream reasoning and assessment."

    eq_rows = payload.get("equation_index")
    if not isinstance(eq_rows, list):
        eq_rows = payload.get("equations")
    eq_index: List[Dict[str, Any]] = []
    if isinstance(eq_rows, list):
        for row in eq_rows:
            if not isinstance(row, dict):
                continue
            eq = _clean_ocr_artifacts(str(row.get("equation") or row.get("equation_text") or ""))
            if not eq or not _equation_is_publishable(eq):
                continue
            concept = str(row.get("concept") or row.get("name") or row.get("title") or "").strip()
            if not concept or _is_noise_concept(concept):
                concept = str(core[0]["name"])
            else:
                names = [str(x.get("name") or "") for x in core]
                if allow_heuristics:
                    best_name, best_score = _best_support_phrase(concept, names)
                    concept = best_name if best_score >= 0.80 else str(core[0]["name"])
                else:
                    concept = _normalize_candidate_phrase(concept) or str(core[0]["name"])
            try:
                imp = int(row.get("importance") or 3)
            except Exception:
                imp = 3
            imp = max(1, min(5, imp))
            eq_index.append(
                {
                    "equation": eq,
                    "concept": concept,
                    "importance": imp,
                    "why": str(row.get("why") or row.get("description") or "llm-link").strip()[:180],
                }
            )

    concept_graph = _sanitize_graph_payload(payload.get("concept_graph"), core)
    return {
        "core_concepts": core[:max_items],
        "equation_index": eq_index,
        "concept_graph": concept_graph,
    }


def _llm_core_map(
    llm: KG2LLMOpenAICompat,
    *,
    title: str,
    md_text: str,
    candidates: List[str],
    equations: List[str],
    max_items: int,
    allow_heuristics: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    response_token_budget = max(256, int(getattr(llm, "max_tokens", 2200) or 2200))
    schema_example = json.dumps(
        {
            "core_concepts": [
                {
                    "name": "example concept",
                    "priority_rank": 1,
                    "why": "brief justification",
                    "prerequisites": [],
                    "related_concepts": [],
                    "bloom_start": "understand",
                    "key_equations": [],
                    "teaching_objectives": [],
                    "common_misconceptions": [],
                    "diagnostic_questions": [],
                    "coaching_prompts": [],
                    "transfer_examples": [],
                    "difficulty_signals": [],
                    "evidence_snippets": [],
                }
            ],
            "equation_index": [],
            "concept_graph": {
                "nodes": [],
                "edges": [],
            },
        },
        ensure_ascii=False,
    )
    doc_sample = _representative_document_sample(md_text, max_chars=12000)
    doc_language = _detect_document_language(md_text)
    prompt = (
        "You are a technical curriculum architect.\n"
        "Return strict JSON only.\n"
        "Build a teaching-first core map from a document.\n"
        "The source text may be in English or French. Extract concepts from either language and preserve precise technical names from the document.\n"
        "Prefer distinct teachable concepts, theorems, channel models, distributions, coding ideas, and inference methods over broad umbrella titles.\n"
        "Output schema:\n"
        "{\n"
        '  "core_concepts":[\n'
        '    {"name":"...", "priority_rank":1, "why":"...", "prerequisites":["..."], "related_concepts":["..."], "bloom_start":"remember|understand|apply|analyze|evaluate|create", "key_equations":["..."], "teaching_objectives":["..."], "common_misconceptions":["..."], "diagnostic_questions":["..."], "coaching_prompts":["..."], "transfer_examples":["..."], "difficulty_signals":["..."], "evidence_snippets":["..."]}\n'
        "  ],\n"
        '  "equation_index":[{"equation":"...", "concept":"...", "importance":1..5, "why":"..."}],\n'
        '  "concept_graph":{"nodes":[{"name":"...", "role":"core|supporting|advanced|bridge", "importance":1..5}], "edges":[{"source":"...", "target":"...", "relation":"prerequisite|builds_on|applies_to|contrasts_with|supports|related_to", "strength":1..5, "why":"..."}]}\n'
        "}\n"
        "Rules:\n"
        "- prioritize foundational concepts first and make the ranking explicit with priority_rank.\n"
        "- use equations to anchor concept understanding.\n"
        "- write pedagogically rich fields for tutoring: misconceptions, diagnostics, coaching prompts, and transfer examples.\n"
        "- make concept_graph consistent with the ranked concepts and prerequisite flow.\n"
        "- keep concept list <= requested max.\n"
        '- top-level keys must be exactly "core_concepts", "equation_index", and "concept_graph".\n'
        "- each core concept must be an object with the required fields.\n"
        "Valid JSON example:\n"
        f"{schema_example}\n"
        f"Document title: {title}\n"
        f"Document language hint: {doc_language}\n"
        f"Max concepts: {max_items}\n"
        "Idea candidates:\n"
        + "\n".join([f"- {x}" for x in candidates[: max(8, max_items * 2)]])
        + "\n\n"
        "Equation candidates:\n"
        + "\n".join([f"- {x}" for x in equations[:80]])
        + "\n\n"
        "Representative document sample:\n"
        + doc_sample
    )
    retry_prompts = [
        (
            prompt,
            True,
            KG2_JSON_SYSTEM_PROMPT,
        ),
        (
            prompt
            + "\n\nCRITICAL OUTPUT RULES:\n"
            + "- Return exactly one JSON object.\n"
            + '- Use top-level keys exactly "core_concepts", "equation_index", and "concept_graph".\n'
            + "- Do not output any prose before or after the JSON object.\n"
            + "- Do not use markdown code fences.\n"
            + '- If you are unsure, return {"core_concepts":[],"equation_index":[],"concept_graph":{"nodes":[],"edges":[]}}.\n',
            False,
            KG2_JSON_SYSTEM_PROMPT,
        ),
        (
            prompt
            + "\n\nFINAL FORMAT REQUIREMENT:\n"
            + 'Return only this schema shape: {"core_concepts":[...],"equation_index":[...],"concept_graph":{"nodes":[...],"edges":[...]}}\n'
            + 'Do not invent alternate keys such as {"code":"system"}.\n'
            + "No explanations. No bullet points. JSON only.\n",
            False,
            KG2_JSON_SYSTEM_PROMPT,
        ),
    ]
    out = ""
    payload: Optional[Dict[str, Any]] = None
    sanitized: Optional[Dict[str, Any]] = None
    last_err = "output_not_json"
    last_preview = ""
    for idx, (attempt_prompt, enforce_json, system_prompt) in enumerate(retry_prompts, start=1):
        out = llm.generate(
            attempt_prompt,
            max_tokens=response_token_budget,
            temperature=0.05,
            system_prompt=system_prompt,
            enforce_json=enforce_json,
        )
        payload = _extract_json_object(out)
        if payload is None:
            last_err = str(llm.last_error or "output_not_json")
            last_preview = llm.last_response_text[:1200] if llm.last_response_text else out[:1200]
            if idx < len(retry_prompts):
                print(f"[kg2][llm] retry_json attempt={idx + 1} reason={last_err}")
            continue
        sanitized = _sanitize_core_payload(
            payload,
            max_items=max_items,
            title=title,
            candidates=candidates,
            equations=equations,
            support_snippets=_sentence_like_segments(md_text, max_segments=220),
            allow_heuristics=allow_heuristics,
        )
        if sanitized is not None:
            break
        last_err = "invalid_payload_schema"
        last_preview = out[:1200]
        if idx < len(retry_prompts):
            repair_prompt = (
                prompt
                + "\n\nYOUR PREVIOUS JSON WAS INVALID FOR THE REQUIRED SCHEMA.\n"
                + f"Previous invalid JSON:\n{json.dumps(payload, ensure_ascii=False)}\n"
                + "Repair it now.\n"
                + 'Return exactly one JSON object with top-level keys "core_concepts", "equation_index", and "concept_graph".\n'
                + 'If you cannot repair it, return {"core_concepts":[],"equation_index":[],"concept_graph":{"nodes":[],"edges":[]}}.\n'
            )
            retry_prompts[idx] = (repair_prompt, False, KG2_JSON_SYSTEM_PROMPT)
            print(f"[kg2][llm] retry_json attempt={idx + 1} reason=invalid_payload_schema")
    if sanitized is None:
        if payload is None:
            err = last_err
            print(f"[kg2][llm] parse_failed error={err}")
            if llm.last_status_code is not None:
                print(f"[kg2][llm] status={llm.last_status_code}")
            if last_preview:
                label = "response_preview" if llm.last_response_text else "content_preview"
                print(f"[kg2][llm] {label}={last_preview}")
            return None, f"parse_failed:{err}"
        print("[kg2][llm] schema_failed error=invalid_payload_schema")
        if last_preview:
            print(f"[kg2][llm] content_preview={last_preview}")
        return None, "schema_failed:invalid_payload_schema"
    return sanitized, ""


def _find_pdfs(inputs: List[Path]) -> List[Path]:
    out: List[Path] = []
    for p in inputs:
        if p.is_file() and p.suffix.lower() == ".pdf":
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.rglob("*.pdf")))
    uniq: List[Path] = []
    seen = set()
    for p in out:
        k = str(p.resolve())
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    return uniq


def _abs_norm_path(path: str | Path) -> str:
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:
        return os.path.abspath(str(path or ""))


def _load_kgocr_index(index_path: Path) -> Tuple[Optional[Dict[str, Any]], str]:
    path = Path(index_path).expanduser()
    if not path.exists():
        return None, f"kgocr_index_not_found:{path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"kgocr_index_invalid_json:{exc}"
    if not isinstance(payload, dict):
        return None, "kgocr_index_not_object"
    items = payload.get("items")
    if not isinstance(items, list):
        return None, "kgocr_index_missing_items"

    by_path: Dict[str, Dict[str, Any]] = {}
    name_rows: Dict[str, List[Dict[str, Any]]] = {}
    for row in items:
        if not isinstance(row, dict):
            continue
        src = str(row.get("source_pdf_resolved") or row.get("source_pdf") or "").strip()
        if not src:
            continue
        src_abs = _abs_norm_path(src)
        by_path[src_abs] = row
        name_key = Path(src_abs).name.lower()
        name_rows.setdefault(name_key, []).append(row)

    by_name: Dict[str, Dict[str, Any]] = {}
    for name_key, rows in name_rows.items():
        if len(rows) == 1:
            by_name[name_key] = rows[0]

    if not by_path:
        return None, "kgocr_index_has_no_source_rows"
    return {
        "path": _abs_norm_path(path),
        "schema": str(payload.get("schema") or "").strip(),
        "by_path": by_path,
        "by_name": by_name,
    }, ""


def _read_markdown_from_kgocr(pdf: Path, kgocr_index: Dict[str, Any]) -> Tuple[str, str, str]:
    by_path = dict(kgocr_index.get("by_path") or {})
    by_name = dict(kgocr_index.get("by_name") or {})
    pdf_abs = _abs_norm_path(pdf)

    row = by_path.get(pdf_abs)
    if row is None:
        row = by_name.get(Path(pdf_abs).name.lower())
    if not isinstance(row, dict):
        return "", "", "kgocr_entry_missing_for_pdf"
    if not bool(row.get("ok")):
        return "", "", f"kgocr_entry_failed:{row.get('error', 'unknown')}"

    quality_gate = row.get("quality_gate")
    if isinstance(quality_gate, dict) and not bool(quality_gate.get("pass")):
        reasons = ",".join([str(x) for x in list(quality_gate.get("reasons") or []) if str(x).strip()])
        return "", "", f"kgocr_quality_gate_failed:{reasons or 'unknown'}"

    md_path_raw = str(row.get("selected_markdown_file") or row.get("markdown_file") or "").strip()
    if not md_path_raw:
        return "", "", "kgocr_markdown_file_missing"
    md_path = Path(md_path_raw).expanduser()
    if not md_path.exists():
        return "", "", f"kgocr_markdown_file_not_found:{md_path}"
    try:
        md_text = _norm_text(md_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return "", "", f"kgocr_markdown_read_failed:{exc}"
    if not md_text.strip():
        return "", "", "kgocr_markdown_empty"

    selected_candidate = str(row.get("selected_candidate") or row.get("pdf_extractor") or "kgocr").strip()
    extractor_used = f"kgocr:{selected_candidate}" if selected_candidate else "kgocr"
    return md_text, extractor_used, ""


def _build_llm(args: argparse.Namespace) -> Tuple[Optional[KG2LLMOpenAICompat], Dict[str, Any]]:
    # KG2 is intentionally forced to the local qwen3:8b runtime to avoid per-run configuration.
    mode = KG2_FORCED_LLM_MODE
    base = str(os.environ.get("KG2_FORCE_BASE_URL", KG2_FORCED_LLM_BASE_URL)).strip() or KG2_FORCED_LLM_BASE_URL
    model = str(os.environ.get("KG2_FORCE_MODEL", KG2_FORCED_LLM_MODEL)).strip() or KG2_FORCED_LLM_MODEL
    timeout = int(args.kg2_llm_timeout)
    max_tokens = int(args.kg2_llm_max_tokens)
    temp = float(args.kg2_llm_temperature)
    api_key = str(args.kg2_llm_api_key or "").strip()
    reasoning_effort = str(os.environ.get("KG2_FORCE_REASONING_EFFORT", "none")).strip().lower()
    if reasoning_effort not in {"none", "low", "medium", "high"}:
        reasoning_effort = "none"

    if args.kg2_use_thronglet_env:
        api_key = (
            api_key
            or str(os.environ.get("THRONGLET_LLM_API_KEY", "")).strip()
            or str(os.environ.get("HF_TOKEN", "")).strip()
        )
        if timeout <= 0:
            timeout = _env_int("THRONGLET_LLM_TIMEOUT", 0)

    if requests is None:
        return None, {"mode": mode, "error": "requests_not_installed"}
    llm = KG2LLMOpenAICompat(
        base_url=base,
        model=model,
        timeout_s=timeout,
        max_tokens=max(256, max_tokens),
        temperature=max(0.0, min(1.0, temp)),
        api_key=api_key,
        reasoning_effort=reasoning_effort,
    )
    return llm, {
        "mode": mode,
        "base_url": base,
        "model": model,
        "timeout": timeout,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "forced_model": True,
    }


def _process_pdf(
    pdf: Path,
    *,
    out_dir: Path,
    llm: Optional[KG2LLMOpenAICompat],
    llm_meta: Dict[str, Any],
    max_items: int,
    max_equations: int,
    extractor_mode: str,
    allow_heuristics: bool = False,
    kgocr_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    started_at = time.perf_counter()
    _kg2_log(
        f"[kg2] start: {pdf.name} "
        f"(extractor={'kgocr' if kgocr_index is not None else str(extractor_mode or 'auto')})"
    )
    _kg2_log(f"[kg2] extract_text: {pdf.name}")
    if kgocr_index is not None:
        md_text, extractor_used, kgocr_error = _read_markdown_from_kgocr(pdf, kgocr_index)
        if kgocr_error:
            return {
                "ok": False,
                "source_pdf": str(pdf),
                "error": f"kgocr:{kgocr_error}",
                "pdf_extractor": "kgocr",
                "kgocr_index": str(kgocr_index.get("path") or ""),
            }
    else:
        md_text, extractor_used = _read_pdf_to_markdown(pdf, extractor_mode=extractor_mode)
    if not md_text:
        return {
            "ok": False,
            "source_pdf": str(pdf),
            "error": "failed_to_extract_text",
            "pdf_extractor": str(extractor_mode or "auto"),
        }
    _kg2_log(
        f"[kg2] extracted_text: {pdf.name} "
        f"(chars={len(md_text)} extractor={extractor_used or str(extractor_mode or 'auto')})"
    )

    equations = _extract_equations(md_text, max_items=max_equations)
    candidate_bundle = _build_document_candidate_bundle(pdf.stem, md_text, equations, shortlist_items=max_items * 2)
    raw_candidates = [str(x).strip() for x in list(candidate_bundle.get("raw_candidates") or []) if str(x).strip()]
    candidates = [str(x).strip() for x in list(candidate_bundle.get("shortlist") or []) if str(x).strip()]
    candidates = [c for c in candidates if not _is_noise_concept(c)]
    llm_candidates = _merge_dedup(candidates + raw_candidates, max_items=max(64, max_items * 4))
    _kg2_log(
        f"[kg2] candidate_bundle: {pdf.name} "
        f"(shortlist={len(candidates)} raw={len(raw_candidates)} equations={len(equations)})"
    )

    core_map: Optional[Dict[str, Any]] = None
    ranking_mode = "llm" if allow_heuristics else "llm_strict"
    llm_error = ""
    if llm is None:
        return {
            "ok": False,
            "source_pdf": str(pdf),
            "error": f"llm_unavailable:{llm_meta.get('error', 'not_configured')}",
                "ranking_mode": ranking_mode,
            }
    timeout_label = "infinite" if llm.timeout_s is None else str(int(llm.timeout_s))
    _kg2_log(
        f"[kg2] llm_request: {pdf.name} "
        f"(model={llm.model} timeout_s={timeout_label} max_concepts={max_items})"
    )
    core_map, llm_error = _llm_core_map(
        llm,
        title=pdf.stem,
        md_text=md_text,
        candidates=llm_candidates,
        equations=equations,
        max_items=max_items,
        allow_heuristics=allow_heuristics,
    )
    if core_map is None:
        return {
            "ok": False,
            "source_pdf": str(pdf),
            "error": f"llm_core_map_failed:{(llm_error or 'unknown').strip() or 'unknown'}",
            "ranking_mode": ranking_mode,
            "pdf_extractor": extractor_used or str(extractor_mode or "auto"),
            "llm_error": str(llm_error or ""),
        }
    _kg2_log(f"[kg2] write_artifacts: {pdf.name}")
    core_rows = list(core_map.get("core_concepts") or [])
    for row in core_rows:
        if not isinstance(row, dict):
            continue
        nm = str(row.get("name") or "").strip()
        if _is_noise_concept(nm):
            continue
        eqs = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
        why = str(row.get("why") or "").strip()
        if not _claim_has_evidence(why, eqs):
            row["why"] = ""
    eq_index = [dict(x) for x in list(core_map.get("equation_index") or []) if isinstance(x, dict)]
    concept_graph = dict(core_map.get("concept_graph") or {})
    canon_eq = _canonical_equations(core_rows, eq_index, max_per_concept=6)
    file_quality_rows: List[Dict[str, Any]] = []
    for row in core_rows:
        if not isinstance(row, dict):
            continue
        file_quality_rows.append(
            {
                "name": str(row.get("name") or "").strip(),
                "why": str(row.get("why") or "").strip(),
                "key_equations": [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()],
                "canonical_equations": [str(x).strip() for x in list(canon_eq.get(str(row.get("name") or "").strip()) or []) if str(x).strip()],
                "evidence_snippets": [str(x).strip() for x in list(row.get("evidence_snippets") or []) if str(x).strip()],
            }
        )
    file_quality = _assess_publish_quality(file_quality_rows, min_concepts=max(4, min(max_items, 6)))

    md_path = out_dir / f"{pdf.stem}.md"
    tex_path = out_dir / f"{pdf.stem}.tex"
    core_path = out_dir / f"{pdf.stem}.core.json"
    compat_subjects_path = out_dir / f"{pdf.stem}.subjects.json"

    md_path.write_text(md_text, encoding="utf-8")
    tex_path.write_text(_md_to_tex(md_text, pdf.stem, equations), encoding="utf-8")

    payload = {
        "source_pdf": str(pdf),
        "markdown_file": str(md_path),
        "latex_file": str(tex_path),
        "pdf_extractor": extractor_used or str(extractor_mode or "auto"),
        "ranking_mode": ranking_mode,
        "llm": dict(llm_meta or {}),
        "idea_candidates": candidates,
        "raw_idea_candidates": raw_candidates,
        "equation_count": len(equations),
        "core_concepts": core_rows,
        "equation_index": eq_index,
        "concept_graph": concept_graph,
        "canonical_equation_dict": canon_eq,
        "quality": file_quality,
        # compatibility with previous version:
        "subjects": core_rows,
    }
    if llm_error:
        payload["llm_error"] = str(llm_error)
    core_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    compat_subjects_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    row_out = {
        "ok": True,
        "source_pdf": str(pdf),
        "markdown_file": str(md_path),
        "latex_file": str(tex_path),
        "core_file": str(core_path),
        "subjects_file": str(compat_subjects_path),
        "pdf_extractor": extractor_used or str(extractor_mode or "auto"),
        "candidate_count": int(len(raw_candidates)),
        "shortlist_count": int(len(candidates)),
        "core_count": len(list(core_map.get("core_concepts") or [])),
        "equation_count": len(equations),
        "ranking_mode": ranking_mode,
        "graph_nodes": len(list(concept_graph.get("nodes") or [])),
        "graph_edges": len(list(concept_graph.get("edges") or [])),
        "quality": file_quality,
    }
    if llm_error:
        row_out["llm_error"] = str(llm_error)
    _kg2_log(
        f"[kg2] finished: {pdf.name} "
        f"(elapsed={_fmt_seconds(time.perf_counter() - started_at)})"
    )
    return row_out


def main() -> int:
    ap = argparse.ArgumentParser(description="kg2: pre-Zeus PDF -> core concept/equation ranking pipeline")
    ap.add_argument("--input", nargs="+", required=True, help="One or more PDF files or directories")
    ap.add_argument("--out", default="Hive_Mind", help="Output folder (default: Hive_Mind)")
    ap.add_argument("--max-subjects", type=int, default=24, help="Max core concepts per document")
    ap.add_argument("--max-equations", type=int, default=120, help="Max extracted equations per document")
    ap.add_argument(
        "--pdf-extractor",
        choices=["auto", "marker", "pymupdf4llm"],
        default=os.environ.get("KG2_PDF_EXTRACTOR", "auto"),
        help="PDF text extraction backend to use (default: auto)",
    )
    ap.add_argument(
        "--min-live-concepts",
        type=int,
        default=None,
        help="Override minimum accepted concepts required for live publish (default: max(4, 4 per successful PDF))",
    )

    # Separate KG2 LLM config (independent from Zeus runtime)
    ap.add_argument("--kg2-llm-mode", default=KG2_FORCED_LLM_MODE)
    ap.add_argument("--kg2-llm-base-url", default=KG2_FORCED_LLM_BASE_URL)
    ap.add_argument("--kg2-llm-model", default=KG2_FORCED_LLM_MODEL)
    ap.add_argument("--kg2-llm-timeout", type=int, default=_env_int("KG2_LLM_TIMEOUT", 0))
    ap.add_argument("--kg2-llm-max-tokens", type=int, default=_env_int("KG2_LLM_MAX_TOKENS", 2200))
    ap.add_argument("--kg2-llm-temperature", type=float, default=_env_float("KG2_LLM_TEMPERATURE", 0.1))
    ap.add_argument("--kg2-llm-api-key", default=os.environ.get("KG2_LLM_API_KEY", ""))
    ap.add_argument("--kg2-use-thronglet-env", action="store_true", help="Fallback to THRONGLET_LLM_* env if KG2_* not set")
    ap.add_argument(
        "--allow-heuristics",
        action="store_true",
        help="Allow heuristic fallback/repair behavior. Default is strict LLM-only ranking and relations.",
    )
    ap.add_argument(
        "--kgocr-index",
        default=os.environ.get("KG2_KGOCR_INDEX", ""),
        help="Optional path to kgocr_index.json. When set, kg2 uses only kgocr OCR-vetted markdown.",
    )
    args = ap.parse_args()

    in_paths = [Path(x).expanduser().resolve() for x in args.input]
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = _find_pdfs(in_paths)
    if not pdfs:
        _kg2_log("[kg2] no PDF files found in --input paths")
        return 2
    _kg2_log(f"[kg2] files_queued: {len(pdfs)}")
    for idx, pdf in enumerate(pdfs, start=1):
        _kg2_log(f"[kg2] queue[{idx}/{len(pdfs)}]: {pdf}")

    kgocr_index: Optional[Dict[str, Any]] = None
    kgocr_index_path = str(args.kgocr_index or "").strip()
    if kgocr_index_path:
        kgocr_index, kgocr_error = _load_kgocr_index(Path(kgocr_index_path))
        if kgocr_index is None:
            _kg2_log(f"[kg2] invalid_kgocr_index:{kgocr_error}")
            return 2
        _kg2_log(f"[kg2] using kgocr index: {kgocr_index.get('path')}")
    else:
        extractor_mode = str(args.pdf_extractor or "auto")
        ready, reason = _pdf_extractor_ready(extractor_mode)
        if not ready:
            _kg2_log(f"[kg2] extractor_unavailable:{reason}")
            _kg2_log("[kg2] install/fix marker or pymupdf4llm before running kg2")
            return 2
        _kg2_log(f"[kg2] extractor_ready: {extractor_mode}")

    llm, llm_meta = _build_llm(args)
    if llm is None:
        degraded_quality = _build_artifact_quality_block([], total_candidate_count=0, publish_ok=False)
        degraded_index = {
            "output_dir": str(out_dir),
            "inputs": [str(x) for x in in_paths],
            "files_seen": len(pdfs),
            "files_ok": 0,
            "files_failed": len(pdfs),
            "llm": llm_meta,
            "kgocr_index": str(kgocr_index.get("path") or "") if kgocr_index is not None else "",
            "items": [],
            "artifact_mode": "degraded_no_publish",
            "quality": degraded_quality,
            "publish_quality": {
                "publish_ok": False,
                "reasons": [f"llm_unavailable:{llm_meta.get('error', 'not_configured')}"],
            },
        }
        index_path = out_dir / "kg2_index.json"
        index_path.write_text(json.dumps(degraded_index, ensure_ascii=False, indent=2), encoding="utf-8")
        _kg2_log(
            f"[kg2] degraded: LLM required for production publish but unavailable "
            f"({llm_meta.get('error', 'not_configured')})"
        )
        _kg2_log(f"[kg2] wrote: {index_path}")
        _kg2_log("[kg2] no live tutor artifacts were generated")
        return 1
    timeout_label = "infinite" if llm.timeout_s is None else str(int(llm.timeout_s))
    _kg2_log(
        f"[kg2] llm_config: mode={llm_meta.get('mode')} base_url={llm_meta.get('base_url')} "
        f"model={llm_meta.get('model')} timeout_s={timeout_label} "
        f"max_tokens={llm_meta.get('max_tokens')} reasoning_effort={llm_meta.get('reasoning_effort')}"
    )
    if llm.timeout_s is None:
        _kg2_log("[kg2] warning: KG2_LLM_TIMEOUT<=0 means requests wait forever")
    _kg2_log("[kg2] llm_preflight: start")
    preflight_ok, preflight_err = _llm_preflight(llm)
    if not preflight_ok:
        _kg2_log(f"[kg2] llm_preflight_failed: {preflight_err}")
        _kg2_log("[kg2] hint: on Ollama this often means the model cannot be loaded into available RAM/VRAM")
        return 2
    _kg2_log("[kg2] llm_preflight: ok")

    results: List[Dict[str, Any]] = []
    for idx, pdf in enumerate(pdfs, start=1):
        _kg2_log(f"[kg2] file_begin[{idx}/{len(pdfs)}]: {pdf.name}")
        row = _process_pdf(
            pdf,
            out_dir=out_dir,
            llm=llm,
            llm_meta=llm_meta,
            max_items=max(4, int(args.max_subjects)),
            max_equations=max(20, int(args.max_equations)),
            extractor_mode=str(args.pdf_extractor or "auto"),
            allow_heuristics=bool(args.allow_heuristics),
            kgocr_index=kgocr_index,
        )
        results.append(row)
        if row.get("ok"):
            _kg2_log(
                f"[kg2] ok: {pdf.name} -> "
                f"{Path(row['markdown_file']).name}, {Path(row['latex_file']).name}, {Path(row['core_file']).name} "
                f"(core={row.get('core_count')} eq={row.get('equation_count')} "
                f"mode={row.get('ranking_mode')} extractor={row.get('pdf_extractor')})"
            )
        else:
            _kg2_log(f"[kg2] failed: {pdf.name} ({row.get('error')})")

    ok_rows = [r for r in results if r.get("ok")]
    index = {
        "output_dir": str(out_dir),
        "inputs": [str(x) for x in in_paths],
        "files_seen": len(results),
        "files_ok": len(ok_rows),
        "files_failed": len(results) - len(ok_rows),
        "llm": llm_meta,
        "kgocr_index": str(kgocr_index.get("path") or "") if kgocr_index is not None else "",
        "items": results,
    }
    index_path = out_dir / "kg2_index.json"

    merged: List[Dict[str, Any]] = []
    llm_graph_edges_raw: List[Dict[str, Any]] = []
    for row in ok_rows:
        try:
            core_path = Path(str(row.get("core_file")))
            obj = json.loads(core_path.read_text(encoding="utf-8"))
            core = list(obj.get("core_concepts") or [])
            canon_map = dict(obj.get("canonical_equation_dict") or {})
            local_name_lookup: Dict[str, str] = {}
            for c0 in core:
                if not isinstance(c0, dict):
                    continue
                nm0 = str(c0.get("name") or "").strip()
                if not nm0:
                    continue
                local_name_lookup[_norm_key(nm0)] = nm0
                local_name_lookup[_normalized_title_key(nm0)] = nm0
                for acr in _acronym_forms(nm0):
                    local_name_lookup[acr] = nm0
            for c in core:
                if not isinstance(c, dict):
                    continue
                name = str(c.get("name") or "").strip()
                if not name or _is_noise_concept(name):
                    continue
                eqs = [str(x).strip() for x in list(c.get("key_equations") or []) if str(x).strip()]
                canon_eqs = [str(x).strip() for x in list(canon_map.get(name) or []) if str(x).strip()]
                evidence_snippets = [str(x).strip() for x in list(c.get("evidence_snippets") or []) if str(x).strip()]
                why = str(c.get("why") or "")
                publishable_eqs = [eq for eq in (eqs + canon_eqs) if _equation_is_publishable(eq)]
                if not _has_grounded_bundle(
                    why,
                    concept_name=name,
                    publishable_eqs=publishable_eqs,
                    evidence_snippets=evidence_snippets,
                ):
                    continue
                merged.append(
                    {
                        "doc": Path(str(row.get("source_pdf"))).stem,
                        "name": name,
                        "concept_id": str(c.get("concept_id") or "").strip(),
                        "priority_rank": int(c.get("priority_rank") or 9999),
                        "bloom_start": str(c.get("bloom_start") or "understand"),
                        "prerequisites": list(c.get("prerequisites") or []),
                        "why": why,
                        "key_equations": eqs,
                        "canonical_equations": canon_eqs[:6],
                        "evidence_snippets": evidence_snippets[:4],
                        "related_concepts": list(c.get("related_concepts") or []),
                        "teaching_objectives": list(c.get("teaching_objectives") or []),
                        "common_misconceptions": list(c.get("common_misconceptions") or []),
                        "diagnostic_questions": list(c.get("diagnostic_questions") or []),
                        "coaching_prompts": list(c.get("coaching_prompts") or []),
                        "transfer_examples": list(c.get("transfer_examples") or []),
                        "difficulty_signals": list(c.get("difficulty_signals") or []),
                    }
                )

            concept_graph = dict(obj.get("concept_graph") or {})
            graph_edges = list(concept_graph.get("edges") or [])
            for ge in graph_edges:
                if not isinstance(ge, dict):
                    continue
                src_raw = str(ge.get("source") or ge.get("from") or "").strip()
                dst_raw = str(ge.get("target") or ge.get("to") or "").strip()
                if not src_raw or not dst_raw:
                    continue
                src = (
                    local_name_lookup.get(_norm_key(src_raw))
                    or local_name_lookup.get(_normalized_title_key(src_raw))
                    or local_name_lookup.get(re.sub(r"[^A-Za-z0-9]", "", _fold_text(src_raw)).upper())
                    or src_raw
                )
                dst = (
                    local_name_lookup.get(_norm_key(dst_raw))
                    or local_name_lookup.get(_normalized_title_key(dst_raw))
                    or local_name_lookup.get(re.sub(r"[^A-Za-z0-9]", "", _fold_text(dst_raw)).upper())
                    or dst_raw
                )
                if not src or not dst or src == dst:
                    continue
                try:
                    strength = int(ge.get("strength") or ge.get("weight") or 3)
                except Exception:
                    strength = 3
                llm_graph_edges_raw.append(
                    {
                        "doc": Path(str(row.get("source_pdf"))).stem,
                        "source_name": src,
                        "target_name": dst,
                        "relation": str(ge.get("relation") or ge.get("type") or "related_to").strip().lower() or "related_to",
                        "strength": max(1, min(5, strength)),
                        "why": str(ge.get("why") or ge.get("rationale") or "").strip()[:220],
                    }
                )
        except Exception:
            continue
    merged = [m for m in merged if m.get("name")]

    if bool(args.allow_heuristics):
        merged, alias_to_canonical, canonicalization_summary = _canonicalize_merged_rows(merged)
    else:
        alias_to_canonical: Dict[str, str] = {}
        for row in merged:
            nm = str(row.get("name") or "").strip()
            aliases = _merge_unique_texts(list(row.get("aliases") or []) + [nm], max_items=16)
            row["aliases"] = aliases
            for alias in aliases:
                alias_to_canonical[alias] = nm
                nkey = _norm_key(alias)
                tkey = _normalized_title_key(alias)
                if nkey:
                    alias_to_canonical[nkey] = nm
                if tkey:
                    alias_to_canonical[tkey] = nm
                for acr in _acronym_forms(alias):
                    alias_to_canonical[acr] = nm
        canonicalization_summary = {
            "before_count": len(merged),
            "after_count": len(merged),
            "merged_count": 0,
            "mode": "llm_strict_no_heuristic_merge",
        }

    merged.sort(key=lambda x: (int(x.get("priority_rank", 9999)), str(x.get("doc", "")), str(x.get("name", ""))))
    for i, row in enumerate(merged, start=1):
        cid = str(row.get("concept_id") or "").strip()
        if not cid:
            cid = f"c{i-1}"
        row["concept_id"] = cid
        row["global_order"] = i

    total_candidate_count = sum(int(row.get("candidate_count") or 0) for row in ok_rows)
    default_min_live_concepts = max(4, len(ok_rows) * 4)
    live_min_concepts = (
        max(1, int(args.min_live_concepts))
        if args.min_live_concepts is not None
        else default_min_live_concepts
    )
    publish_quality = _assess_publish_quality(merged, min_concepts=live_min_concepts)
    publish_quality["default_min_concepts"] = int(default_min_live_concepts)
    publish_quality["configured_min_concepts"] = int(live_min_concepts)
    production_reasons: List[str] = []
    if len(ok_rows) != len(results):
        production_reasons.append(f"file_failures:{len(results) - len(ok_rows)}")
    fallback_rows = [
        row for row in ok_rows
        if str(row.get("ranking_mode") or "").strip().lower() not in {"llm", "llm_strict"}
    ]
    if fallback_rows:
        production_reasons.append(f"non_llm_rows:{len(fallback_rows)}")
    if llm is None:
        production_reasons.append(f"llm_unavailable:{llm_meta.get('error', 'not_configured')}")
    publish_reasons = list(publish_quality.get("reasons") or [])
    for reason in production_reasons:
        if reason not in publish_reasons:
            publish_reasons.append(reason)
    publish_quality["reasons"] = publish_reasons
    publish_live = bool(publish_quality.get("publish_ok")) and not production_reasons
    publish_quality["publish_ok"] = bool(publish_live)
    publish_quality["production_reasons"] = production_reasons
    publish_quality["llm_required_for_live_publish"] = True
    artifact_quality = _build_artifact_quality_block(
        merged,
        total_candidate_count=total_candidate_count,
        publish_ok=publish_live,
    )
    artifact_suffix = "" if publish_live else ".draft"

    plan_path = out_dir / f"kg2_curriculum_plan{artifact_suffix}.json"
    plan_payload = {
        "items": merged,
        "summary": {
            "total_items": len(merged),
            "docs": sorted(list({str(x.get("doc")) for x in merged if x.get("doc")})),
            "canonicalization": canonicalization_summary,
            "publish_quality": publish_quality,
        },
    }
    plan_path.write_text(
        json.dumps(plan_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Canonical simple-schema contract for Zeus KG provider.
    # This eliminates reliance on ranked_summary fallbacks.
    concepts: Dict[str, Dict[str, Any]] = {}
    name_to_cid: Dict[str, str] = {}
    for row in merged:
        cid = str(row.get("concept_id") or "").strip()
        if not cid:
            continue
        nm = str(row.get("name") or "").strip()
        if not nm:
            continue
        why = str(row.get("why") or "").strip()
        eqs = [str(x).strip() for x in list(row.get("key_equations") or []) if str(x).strip()]
        canon_eqs = [str(x).strip() for x in list(row.get("canonical_equations") or []) if str(x).strip()]
        evidence_snippets = [str(x).strip() for x in list(row.get("evidence_snippets") or []) if str(x).strip()]
        if not canon_eqs:
            canon_eqs = [str(x).strip() for x in list(eqs) if str(x).strip()]
        publishable_eqs = [eq for eq in canon_eqs if _equation_is_publishable(eq)]
        if not _has_grounded_bundle(
            why,
            concept_name=nm,
            publishable_eqs=publishable_eqs,
            evidence_snippets=evidence_snippets,
        ):
            continue
        claims: List[str] = []
        if _why_is_specific_and_useful(why, concept_name=nm):
            claims.append(why)
        claims.extend([f"Core equation: {eq}" for eq in publishable_eqs[:4]])
        evidence = []
        if _why_is_specific_and_useful(why, concept_name=nm):
            evidence.append({"text": why, "score": 0.90, "domain_tags": ["summary"]})
        for snippet in evidence_snippets[:4]:
            evidence.append({"text": snippet, "score": 0.84, "domain_tags": ["snippet"]})
        for eq in publishable_eqs[:6]:
            evidence.append({"text": eq, "score": 0.88, "domain_tags": ["equation"]})
        if not evidence:
            continue
        concepts[cid] = {
            "name": nm,
            "definition": why,
            "key_claims": claims[:6],
            "evidence": evidence[:8],
            "canonical_equations": publishable_eqs[:6],
            "prereqs": list(row.get("prerequisites") or []),
            "related_concepts": list(row.get("related_concepts") or []),
            "neighbors": [],
            "rank": int(row.get("global_order") or 9999),
            "importance_score": float(max(0.0, 1000.0 - float(row.get("global_order") or 9999))),
            "summary": why,
            "aliases": _merge_unique_texts(list(row.get("aliases") or []) + [nm], max_items=16),
            "domain": str(row.get("doc") or ""),
            "domain_tags": [str(row.get("doc") or "")] if str(row.get("doc") or "").strip() else [],
            "bloom_start": str(row.get("bloom_start") or "understand"),
            "teaching_objectives": _coerce_text_list(row.get("teaching_objectives"), max_items=6, min_len=8),
            "common_misconceptions": _coerce_text_list(row.get("common_misconceptions"), max_items=6, min_len=8),
            "diagnostic_questions": _coerce_text_list(row.get("diagnostic_questions"), max_items=6, min_len=8),
            "coaching_prompts": _coerce_text_list(row.get("coaching_prompts"), max_items=6, min_len=8),
            "transfer_examples": _coerce_text_list(row.get("transfer_examples"), max_items=6, min_len=8),
            "difficulty_signals": _coerce_text_list(row.get("difficulty_signals"), max_items=6, min_len=6),
            "metrics": {"total_connections": float(max(0.0, 1000.0 - float(row.get("global_order") or 9999)))},
        }
        nk = _norm_key(nm)
        if nk and nk not in name_to_cid:
            name_to_cid[nk] = cid
        for alias in list(concepts[cid].get("aliases") or []):
            alias_key = _norm_key(alias)
            title_key = _normalized_title_key(alias)
            if alias_key and alias_key not in name_to_cid:
                name_to_cid[alias_key] = cid
            if title_key and title_key not in name_to_cid:
                name_to_cid[title_key] = cid
            for acr in _acronym_forms(alias):
                if acr and acr not in name_to_cid:
                    name_to_cid[acr] = cid

    graph_edges: List[Dict[str, Any]] = []
    graph_edge_seen = set()
    adjacency: Dict[str, set[str]] = {cid: set() for cid in concepts.keys()}

    def _resolve_name_to_cid(text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""
        canonical = (
            alias_to_canonical.get(raw)
            or alias_to_canonical.get(_norm_key(raw))
            or alias_to_canonical.get(_normalized_title_key(raw))
            or alias_to_canonical.get(re.sub(r"[^A-Za-z0-9]", "", _fold_text(raw)).upper())
            or raw
        )
        return (
            name_to_cid.get(_norm_key(canonical))
            or name_to_cid.get(_normalized_title_key(canonical))
            or name_to_cid.get(re.sub(r"[^A-Za-z0-9]", "", _fold_text(canonical)).upper())
            or ""
        )

    def _add_graph_edge(source_id: str, target_id: str, relation: str, strength: int, why: str) -> None:
        src = str(source_id or "").strip()
        dst = str(target_id or "").strip()
        rel = str(relation or "related_to").strip().lower() or "related_to"
        if not src or not dst or src == dst:
            return
        if src not in concepts or dst not in concepts:
            return
        edge_key = f"{src}|{dst}|{rel}"
        if edge_key in graph_edge_seen:
            return
        graph_edge_seen.add(edge_key)
        graph_edges.append(
            {
                "source": src,
                "target": dst,
                "relation": rel,
                "strength": int(max(1, min(5, int(strength or 3)))),
                "why": str(why or "").strip()[:220],
            }
        )
        adjacency.setdefault(src, set()).add(dst)
        adjacency.setdefault(dst, set()).add(src)

    # Resolve LLM-provided prerequisites/relations and wire graph edges.
    ordered_cids = [str(r.get("concept_id") or "").strip() for r in merged if str(r.get("concept_id") or "").strip() and str(r.get("concept_id") or "").strip() in concepts]
    for cid in ordered_cids:
        node = concepts.get(cid)
        if not node:
            continue
        resolved_prereqs: List[Dict[str, str]] = []
        for p in list(node.get("prereqs") or []):
            ps = str(p).strip()
            if not ps:
                continue
            pid = _resolve_name_to_cid(ps)
            if pid and pid in concepts and pid != cid:
                resolved_prereqs.append({"id": pid, "name": str(concepts.get(pid, {}).get("name") or ps)})
                _add_graph_edge(pid, cid, "prerequisite", 5, "LLM prerequisite relation")
            else:
                resolved_prereqs.append({"id": ps, "name": ps})
        node["prereqs"] = resolved_prereqs[:12]

        resolved_related: List[Dict[str, str]] = []
        for rel in list(node.get("related_concepts") or []):
            rel_text = str(rel).strip()
            if not rel_text:
                continue
            rid = _resolve_name_to_cid(rel_text)
            if rid and rid in concepts and rid != cid:
                resolved_related.append({"id": rid, "name": str(concepts.get(rid, {}).get("name") or rel_text)})
                _add_graph_edge(cid, rid, "related_to", 3, "LLM related concept relation")
            else:
                resolved_related.append({"id": rel_text, "name": rel_text})
        node["related_concepts"] = resolved_related[:12]

    # Add explicit LLM graph edges emitted per document.
    for ge in list(llm_graph_edges_raw or []):
        src_cid = _resolve_name_to_cid(str(ge.get("source_name") or ""))
        dst_cid = _resolve_name_to_cid(str(ge.get("target_name") or ""))
        if not src_cid or not dst_cid:
            continue
        _add_graph_edge(
            src_cid,
            dst_cid,
            str(ge.get("relation") or "related_to"),
            int(ge.get("strength") or 3),
            str(ge.get("why") or ""),
        )

    degree_by_cid: Dict[str, int] = {cid: len(set(adjacency.get(cid) or set())) for cid in concepts.keys()}
    for cid, node in concepts.items():
        neighbor_ids = sorted(
            list(adjacency.get(cid) or []),
            key=lambda nid: (-int(degree_by_cid.get(nid, 0)), str(concepts.get(nid, {}).get("name") or nid).lower()),
        )
        node["neighbors"] = [
            {"id": nid, "name": str(concepts.get(nid, {}).get("name") or nid)}
            for nid in neighbor_ids[:16]
        ]
        node["metrics"] = dict(node.get("metrics") or {})
        node["metrics"]["degree"] = int(degree_by_cid.get(cid, 0))
        node["metrics"]["total_connections"] = float(degree_by_cid.get(cid, 0))

    graph_nodes = [
        {
            "id": cid,
            "name": str(node.get("name") or cid),
            "degree": int(degree_by_cid.get(cid, 0)),
            "rank": int(node.get("rank") or 9999),
            "importance_score": float(node.get("importance_score") or 0.0),
            "bloom_start": str(node.get("bloom_start") or "understand"),
            "domain": str(node.get("domain") or ""),
        }
        for cid, node in concepts.items()
    ]
    graph_nodes.sort(key=lambda row: (-int(row.get("degree") or 0), int(row.get("rank") or 9999), str(row.get("name") or "").lower()))
    concept_graph_payload = {
        "nodes": graph_nodes,
        "edges": graph_edges,
        "stats": {
            "node_count": len(graph_nodes),
            "edge_count": len(graph_edges),
            "top_core_concepts": [
                {"id": str(n.get("id") or ""), "name": str(n.get("name") or ""), "degree": int(n.get("degree") or 0)}
                for n in graph_nodes[:12]
            ],
        },
    }

    plan_payload["concept_graph"] = concept_graph_payload
    plan_payload["summary"] = dict(plan_payload.get("summary") or {})
    plan_payload["summary"]["graph_stats"] = dict(concept_graph_payload.get("stats") or {})
    plan_path.write_text(
        json.dumps(plan_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tutor_ready_payload = {
        "schema": "simple",
        "source": "kg2",
        "concepts": concepts,
        "concept_graph": concept_graph_payload,
        "quality": artifact_quality,
        "summary": plan_payload.get("summary") or {},
    }
    tutor_ready_path = out_dir / f"tutor_ready{artifact_suffix}.json"
    tutor_ready_path.write_text(json.dumps(tutor_ready_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    index["quality"] = artifact_quality
    index["publish_quality"] = publish_quality
    index["artifact_mode"] = "live" if publish_live else "draft_only"
    index["ranking_mode"] = "llm" if bool(args.allow_heuristics) else "llm_strict"
    index["published_paths"] = {
        "plan": str(plan_path),
        "tutor_ready": str(tutor_ready_path),
    }
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    _kg2_log(f"[kg2] wrote: {index_path}")
    _kg2_log(f"[kg2] wrote: {plan_path}")
    _kg2_log(f"[kg2] wrote: {tutor_ready_path}")
    if not publish_live:
        _kg2_log(f"[kg2] publish_blocked: {', '.join(list(publish_quality.get('reasons') or [])) or 'quality_gate_failed'}")
        _kg2_log("[kg2] live artifacts preserved; wrote draft artifacts only")
        _kg2_log("[kg2] next: review *.draft.json, add stronger source PDFs, or rerun with --min-live-concepts before ingest")
    else:
        _kg2_log("[kg2] next: run ':rag ingest Hive_Mind --reset' before Zeus tutoring")
    if len(ok_rows) != len(results):
        _kg2_log(f"[kg2] completed_with_errors: {len(results) - len(ok_rows)} file(s) failed")
        return 1
    if not publish_live:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

