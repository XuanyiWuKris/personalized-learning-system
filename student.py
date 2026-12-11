"""Reproducible, parameterized students for controlled tutoring experiments.

The response and learning rules are explicit simulation assumptions, not fitted
models of real children. Skills are independent, every practice item supplies
feedback, and correctness depends on skill/difficulty rather than item text.
Parameter sampling, practice answers, and assessments use separate random streams.
Only ``Response(correct=...)`` is returned to the tutoring environment; hidden
parameters and mastery diagnostics are available separately for audit logs.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from random import Random
from types import MappingProxyType

from config import DIFFICULTIES, TOPICS
from mocks import PROFILE_METADATA
from tutoring import Question, Response


SPLITS = ("train", "validation", "test")


def _seed(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Student seeds must be integers.")
    return value


def _split(value: str) -> str:
    if value not in SPLITS:
        raise ValueError(f"Student split must be one of {SPLITS}.")
    return value


def _number(value, name: str, lower=None, upper=None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite.") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if lower is not None and result < lower:
        raise ValueError(f"{name} must be at least {lower}.")
    if upper is not None and result > upper:
        raise ValueError(f"{name} must be at most {upper}.")
    return result


def _values(values: Mapping, name: str) -> Mapping:
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{name} must be a nonempty mapping.")
    result = {}
    for topic, value in values.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"{name} must use nonempty skill names.")
        result[topic] = _number(value, f"{name}[{topic}]", 0, 1)
    return MappingProxyType(result)


def _range(values, name: str) -> tuple[float, float]:
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"{name} must contain two endpoints.")
    low, high = (_number(value, name, 0, 1) for value in values)
    if low > high:
        raise ValueError(f"{name} endpoints must be ordered.")
    return low, high


@dataclass(frozen=True)
class DynamicsConfig:
    """Shared response and learning mechanism, with a sensitivity multiplier."""

    response_temperature: float = 0.15
    learning_offset: float = 0.08
    learning_width: float = 0.20
    learning_scale: float = 1.0
    difficulty_values: tuple[tuple[str, float], ...] = tuple(
        zip(DIFFICULTIES, (0.25, 0.50, 0.75))
    )

    def __post_init__(self):
        temperature = _number(self.response_temperature, "response_temperature")
        width = _number(self.learning_width, "learning_width")
        if temperature <= 0 or width <= 0:
            raise ValueError("Response temperature and learning width must be positive.")
        object.__setattr__(self, "response_temperature", temperature)
        object.__setattr__(self, "learning_width", width)
        object.__setattr__(self, "learning_offset", _number(self.learning_offset, "learning_offset", -1, 1))
        object.__setattr__(self, "learning_scale", _number(self.learning_scale, "learning_scale", 0))

        raw = self.difficulty_values
        pairs = tuple(raw.items()) if isinstance(raw, Mapping) else tuple(raw)
        if not pairs:
            raise ValueError("Difficulty values must not be empty.")
        normalized = []
        labels = set()
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Difficulty values must be (label, value) pairs.")
            label, value = pair
            if not isinstance(label, str) or not label.strip() or label in labels:
                raise ValueError("Difficulty labels must be unique nonempty strings.")
            labels.add(label)
            value = _number(value, f"difficulty_values[{label}]", 0, 1)
            if normalized and value <= normalized[-1][1]:
                raise ValueError("Difficulty values must be strictly increasing.")
            normalized.append((label, value))
        object.__setattr__(self, "difficulty_values", tuple(normalized))

    def to_dict(self) -> dict:
        return {
            "response_temperature": self.response_temperature,
            "learning_offset": self.learning_offset,
            "learning_width": self.learning_width,
            "learning_scale": self.learning_scale,
            "difficulty_values": dict(self.difficulty_values),
        }


@dataclass(frozen=True)
class PopulationConfig:
    """Within-profile variation; knowledge and pace are sampled independently."""

    weak_mastery_range: tuple[float, float] = (0.16, 0.28)
    strong_mastery_range: tuple[float, float] = (0.60, 0.72)
    slow_rate_range: tuple[float, float] = (0.12, 0.16)
    fast_rate_range: tuple[float, float] = (0.24, 0.32)

    def __post_init__(self):
        for name in ("weak_mastery_range", "strong_mastery_range", "slow_rate_range", "fast_rate_range"):
            object.__setattr__(self, name, _range(getattr(self, name), name))
        if self.weak_mastery_range[1] >= self.strong_mastery_range[0]:
            raise ValueError("Weak and strong mastery ranges must be strictly separated.")
        if self.slow_rate_range[1] >= self.fast_rate_range[0]:
            raise ValueError("Slow and fast learning-rate ranges must be strictly separated.")

    def to_dict(self) -> dict:
        return {
            name: list(getattr(self, name))
            for name in ("weak_mastery_range", "strong_mastery_range", "slow_rate_range", "fast_rate_range")
        }


@dataclass(frozen=True)
class StudentParameters:
    """An immutable individual, including its population label and split identity."""

    initial_mastery: Mapping[str, float]
    learning_rates: Mapping[str, float]
    profile_name: str = ""
    student_id: str = ""
    split: str = "validation"

    def __post_init__(self):
        initial = _values(self.initial_mastery, "initial_mastery")
        rates = _values(self.learning_rates, "learning_rates")
        if set(initial) != set(rates):
            raise ValueError("Initial mastery and learning rates must cover the same skills.")
        if not isinstance(self.profile_name, str) or not isinstance(self.student_id, str):
            raise ValueError("Student profile names and IDs must be strings.")
        object.__setattr__(self, "initial_mastery", initial)
        object.__setattr__(self, "learning_rates", rates)
        _split(self.split)

    @classmethod
    def from_profile(
        cls, profile: Mapping[str, tuple[float, float]], profile_name: str = "",
        student_id: str = "", split: str = "validation",
    ):
        if not isinstance(profile, Mapping) or not profile:
            raise ValueError("A fixed profile must be a nonempty skill mapping.")
        initial, rates = {}, {}
        for topic, values in profile.items():
            try:
                initial[topic], rates[topic] = values
            except (ValueError, TypeError) as error:
                raise ValueError("Each profile value must be a (mastery, learning rate) pair.") from error
        return cls(initial, rates, profile_name, student_id, split)

    def to_dict(self) -> dict:
        return {
            "profile_name": self.profile_name,
            "student_id": self.student_id,
            "split": self.split,
            "initial_mastery": dict(self.initial_mastery),
            "learning_rates": dict(self.learning_rates),
        }


def sample_parameters(
    profile_name: str, seed: int, split: str, population: PopulationConfig | None = None,
) -> StudentParameters:
    """Sample an individual in a reproducible, split-specific namespace.

    For a given weak skill, seed, and split, slow/fast profiles share exactly the
    same initial knowledge. A separate random quantile controls learning speed.
    Independent split namespaces create new IID individuals, not an OOD test.
    """
    _seed(seed)
    _split(split)
    if not isinstance(profile_name, str) or profile_name not in PROFILE_METADATA:
        raise ValueError(f"Unknown student profile: {profile_name!r}")
    if population is not None and not isinstance(population, PopulationConfig):
        raise ValueError("population must be a PopulationConfig.")
    population = population or PopulationConfig()
    metadata = PROFILE_METADATA[profile_name]
    weak_topic, pace = metadata["weak_topic"], metadata["pace"]
    mastery_rng = Random(f"student-parameters:{split}:mastery:{weak_topic}:{seed}")
    initial = {
        topic: mastery_rng.uniform(*(
            population.weak_mastery_range if topic == weak_topic else population.strong_mastery_range
        ))
        for topic in TOPICS
    }
    rate_rng = Random(f"student-parameters:{split}:pace:{seed}")
    interval = population.slow_rate_range if pace == "slow" else population.fast_rate_range
    rate = rate_rng.uniform(*interval)
    return StudentParameters(
        initial, dict.fromkeys(TOPICS, rate), profile_name,
        f"{split}:{profile_name}:{seed}", split,
    )


@dataclass(frozen=True)
class StudentDiagnostic:
    """Privileged transition data for diagnostics, never policy input."""

    step: int
    question_id: str
    topic: str
    difficulty: str
    probability_correct: float
    correct: bool
    mastery_before: Mapping[str, float]
    mastery_after: Mapping[str, float]
    learning_gain: float

    def __post_init__(self):
        object.__setattr__(self, "mastery_before", MappingProxyType(dict(self.mastery_before)))
        object.__setattr__(self, "mastery_after", MappingProxyType(dict(self.mastery_after)))

    def to_dict(self) -> dict:
        return {
            "step": self.step, "question_id": self.question_id, "topic": self.topic,
            "difficulty": self.difficulty, "probability_correct": self.probability_correct,
            "correct": self.correct, "mastery_before": dict(self.mastery_before),
            "mastery_after": dict(self.mastery_after), "learning_gain": self.learning_gain,
        }


class StudentSimulator:
    """A fixed individual or a reproducibly sampled member of one profile.

    A string source samples fresh parameters on each reset. A StudentParameters
    source restores the same individual and retains the split stored in those
    parameters. Call reset before answering, assessing, or reading diagnostics.
    """

    def __init__(
        self, source: str | StudentParameters, *, split: str = "train",
        dynamics: DynamicsConfig | None = None, population: PopulationConfig | None = None,
        record_diagnostics: bool = False,
    ):
        _split(split)
        if isinstance(source, str):
            if source not in PROFILE_METADATA:
                raise ValueError(f"Unknown student profile: {source!r}")
        elif not isinstance(source, StudentParameters):
            raise ValueError("source must be a profile name or StudentParameters.")
        if dynamics is not None and not isinstance(dynamics, DynamicsConfig):
            raise ValueError("dynamics must be a DynamicsConfig.")
        if population is not None and not isinstance(population, PopulationConfig):
            raise ValueError("population must be a PopulationConfig.")
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be a boolean.")
        self.source = source
        self.split = source.split if isinstance(source, StudentParameters) else split
        self.dynamics = dynamics or DynamicsConfig()
        self.population = population or PopulationConfig()
        self.record_diagnostics = record_diagnostics
        self.challenge = MappingProxyType(dict(self.dynamics.difficulty_values))
        self.parameters: StudentParameters | None = None
        self.mastery: dict[str, float] = {}
        self.rng = Random(0)
        self.diagnostics: list[StudentDiagnostic] = []
        self._step = 0

    def reset(self, seed: int) -> None:
        _seed(seed)
        self.parameters = (
            sample_parameters(self.source, seed, self.split, self.population)
            if isinstance(self.source, str) else self.source
        )
        self.mastery = dict(self.parameters.initial_mastery)
        self.rng = Random(seed)
        self.diagnostics = []
        self._step = 0

    def _require_reset(self) -> StudentParameters:
        if self.parameters is None:
            raise RuntimeError("Reset the student before using it.")
        return self.parameters

    def probability_correct(self, topic: str, difficulty: str) -> float:
        self._require_reset()
        if topic not in self.mastery or difficulty not in self.challenge:
            raise ValueError(f"Question is outside the student's scope: {(topic, difficulty)}")
        value = (self.mastery[topic] - self.challenge[difficulty]) / self.dynamics.response_temperature
        # The branches avoid exp overflow even for tiny positive temperatures.
        if value >= 0:
            return 1 / (1 + math.exp(-value))
        exponential = math.exp(value)
        return exponential / (1 + exponential)

    def answer(self, question: Question) -> Response:
        parameters = self._require_reset()
        topic, difficulty = question.topic, question.difficulty
        probability = self.probability_correct(topic, difficulty)
        before = dict(self.mastery) if self.record_diagnostics else None
        correct = self.rng.random() < probability
        mastery = self.mastery[topic]
        gap = (
            (self.challenge[difficulty] - mastery - self.dynamics.learning_offset)
            / self.dynamics.learning_width
        )
        # Beyond this range the Gaussian is below floating-point precision.
        matching = math.exp(-0.5 * gap * gap) if abs(gap) < 40 else 0.0
        gain = self.dynamics.learning_scale * parameters.learning_rates[topic] * (1 - mastery) * matching
        self.mastery[topic] = min(1.0, max(0.0, mastery + gain))
        self._step += 1
        if self.record_diagnostics:
            self.diagnostics.append(StudentDiagnostic(
                self._step, question.id, topic, difficulty, probability, correct,
                before, self.mastery, self.mastery[topic] - mastery,
            ))
        return Response(correct)

    def assess(self, questions: tuple[Question, ...], seed: int) -> float:
        self._require_reset()
        _seed(seed)
        if not questions:
            raise ValueError("Assessment must contain at least one question.")
        probabilities = {
            (question.topic, question.difficulty): self.probability_correct(question.topic, question.difficulty)
            for question in questions
        }
        rng = Random(seed)
        return sum(
            rng.random() < probabilities[question.topic, question.difficulty]
            for question in questions
        ) / len(questions)

    def expected_score(self, questions: tuple[Question, ...]) -> float:
        self._require_reset()
        if not questions:
            raise ValueError("Expected-score assessment must contain at least one question.")
        return sum(self.probability_correct(q.topic, q.difficulty) for q in questions) / len(questions)

    def diagnostic_state(self) -> dict:
        parameters = self._require_reset()
        return {
            "parameters": parameters.to_dict(), "mastery": dict(self.mastery),
            "step": self._step, "dynamics": self.dynamics.to_dict(),
        }
