"""
Contracts for Thronglet 6.1 tutoring agent: Bloom levels, intents, KG context, rubric results.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def rolling_mean(xs: List[float], k: int = 5) -> float:
    if not xs:
        return 0.0
    return sum(xs[-k:]) / min(len(xs), k)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class BloomLevel(enum.Enum):
    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"
    EVALUATE = "evaluate"
    CREATE = "create"


@dataclass
class BloomState:
    concept_id: str
    current: BloomLevel = BloomLevel.REMEMBER
    history: List[BloomLevel] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    stuck: int = 0

    def advance(self, level: BloomLevel, score: float):
        self.history.append(level)
        self.scores.append(clamp01(score))
        self.current = level
        if score < 0.4:
            self.stuck += 1
        else:
            self.stuck = max(0, self.stuck - 1)


class TutorIntent(enum.Enum):
    EXPLAIN = "explain"
    ANALOGY = "analogy"
    SOCRATIC = "socratic"
    HINT = "hint"
    EXAMPLE = "example"
    QUIZ = "quiz"
    PREREQ = "prereq"
    SPACED_RECALL = "spaced_recall"
    DIFF_DOWN = "difficulty_down"
    DIFF_UP = "difficulty_up"
    SUMMARY = "summary"
    TEACH_BACK = "teach_back"
    OTHER = "other"


@dataclass
class EvidenceSnippet:
    text: str
    score: float = 0.0
    source: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    domain_tags: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    def has_embedding(self) -> bool:
        return bool(self.embedding)


@dataclass
class KGContext:
    concept_id: str
    concept_title: str
    concept_aliases: List[str] = field(default_factory=list)
    canonical_definition: str = ""
    key_claims: List[str] = field(default_factory=list)
    evidence: List[EvidenceSnippet] = field(default_factory=list)
    worked_examples: List[str] = field(default_factory=list)
    prereqs: List[str] = field(default_factory=list)
    neighbors: List[str] = field(default_factory=list)
    summary: str = ""
    domain: str = ""
    domain_tags: List[str] = field(default_factory=list)


@dataclass
class AssessmentSpec:
    concept_id: str
    bloom: BloomLevel
    prompt_to_student: str
    rubric_notes: str
    target_claims: List[str] = field(default_factory=list)
    prereq_focus: Optional[str] = None
    question_id: str = ""
    answer_type: str = "explanation"  # numeric | exact | definition | explanation | application | comparison
    expected_answers: List[str] = field(default_factory=list)
    required_points: List[str] = field(default_factory=list)
    optional_points: List[str] = field(default_factory=list)
    common_wrong_answers: List[str] = field(default_factory=list)
    passing_threshold: float = 0.65


@dataclass
class RubricResult:
    score: float
    rationale_short: str
    confidence: float
    missing_prereq: Optional[str] = None
    bloom_level: Optional[BloomLevel] = None
    raw: Optional[str] = None
    passed: Optional[bool] = None
    matched_points: List[str] = field(default_factory=list)
    missing_points: List[str] = field(default_factory=list)
    misconceptions: List[str] = field(default_factory=list)
    feedback_to_student: str = ""
    next_action: str = ""
    grading_failed: bool = False


@dataclass
class StudentProfile:
    student_id: str = "anon"
    verbosity: str = "short"  # "short" | "medium" | "long"
    preferred_bloom: Optional[BloomLevel] = None
    mastery: Dict[str, float] = field(default_factory=dict)
    last_scores: Dict[str, float] = field(default_factory=dict)
    stuck_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class TutorTurn:
    tutor_text: str
    student_text: str
    action_name: str
    concept_id: str
    bloom_level: BloomLevel
    reward: float = 0.0
    rubric: Optional[RubricResult] = None
    intent: Optional[TutorIntent] = None
    ts: str = field(default_factory=now_iso)


def verbosity_to_rule(v: str) -> str:
    v = (v or "").lower()
    if v.startswith("long"):
        return "Provide up to 5 sentences."
    if v.startswith("medium"):
        return "Provide up to 3 sentences."
    return "Provide 1-2 concise sentences."
