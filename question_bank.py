"""Generate reproducible, exactly graded fraction exercises in nine item classes.

Difficulty is defined by transparent arithmetic rules, not calibrated human
response data. Build all assessment forms before drawing practice questions.
Forms reserve actual expressions, so practice never reuses assessment content.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import gcd, lcm
from random import Random

from config import DIFFICULTIES, TOPICS
from tutoring import Action, Question


@dataclass(frozen=True)
class _Item:
    left: Fraction
    operator: str
    right: Fraction

    @property
    def text(self) -> str:
        return f"Compute ({self.left}) {self.operator} ({self.right})."

    @property
    def answer(self) -> Fraction:
        if self.operator == "+":
            return self.left + self.right
        if self.operator == "-":
            return self.left - self.right
        if self.operator == "*":
            return self.left * self.right
        return self.left / self.right


@lru_cache(maxsize=None)
def _proper_fractions(max_denominator: int) -> tuple[Fraction, ...]:
    return tuple(sorted(
        Fraction(numerator, denominator)
        for denominator in range(2, max_denominator + 1)
        for numerator in range(1, denominator)
        if gcd(numerator, denominator) == 1
    ))


def _matches(topic: str, difficulty: str, left: Fraction, right: Fraction) -> bool:
    """Classify already reduced, positive proper operands."""
    if topic == "fraction_add_subtract":
        a, b = left.denominator, right.denominator
        if difficulty == "easy":
            return a == b
        if difficulty == "medium":
            return a != b and (a % b == 0 or b % a == 0)
        return a % b != 0 and b % a != 0 and lcm(a, b) >= 24

    unit_pair = left.numerator == right.numerator == 1
    if difficulty == "easy":
        return unit_pair
    if topic == "fraction_multiply":
        cancellation_directions = (
            int(gcd(left.numerator, right.denominator) > 1)
            + int(gcd(right.numerator, left.denominator) > 1)
        )
    else:
        # After a/b divided by c/d becomes a*d / (b*c), these are the
        # two possible cross-cancellations of the resulting multiplication.
        cancellation_directions = (
            int(gcd(left.numerator, right.numerator) > 1)
            + int(gcd(right.denominator, left.denominator) > 1)
        )
    if difficulty == "medium":
        return not unit_pair and cancellation_directions <= 1
    if topic == "fraction_divide":
        # Equal numerators/denominators or an integer quotient can make an
        # otherwise doubly cancellable division collapse to a simple shortcut.
        return (
            cancellation_directions == 2
            and left.numerator != right.numerator
            and left.denominator != right.denominator
            and (left / right).denominator != 1
        )
    return cancellation_directions == 2


@lru_cache(maxsize=None)
def _candidate_pool(topic: str, difficulty: str, operator: str) -> tuple[_Item, ...]:
    # Unit-fraction easy pools also use denominator 20, leaving enough distinct
    # content for three 12-item forms, a probe form, and 27 repeated actions.
    maximum = 12 if difficulty == "medium" else 20
    operands = _proper_fractions(maximum)
    items = []
    for left in operands:
        for right in operands:
            if operator in ("+", "*") and left > right:
                continue  # Do not treat operand swaps as distinct content.
            if operator == "-" and left <= right:
                continue  # Positive differences only; no zero-result items.
            if operator == "/" and left == right:
                continue  # No identity quotients.
            if _matches(topic, difficulty, left, right):
                items.append(_Item(left, operator, right))
    return tuple(items)


class _DrawBag:
    """Sparse Fisher-Yates draws: O(1) work/storage per sampled pool element."""

    def __init__(self, pool: tuple[_Item, ...], rng: Random):
        self.pool = pool
        self.rng = rng
        self.remaining = len(pool)
        self.swaps: dict[int, int] = {}

    def draw(self) -> _Item:
        if not self.remaining:
            raise RuntimeError("Practice item pool exhausted; reset for a new episode.")
        position = self.rng.randrange(self.remaining)
        selected = self.swaps.get(position, position)
        final_position = self.remaining - 1
        self.swaps[position] = self.swaps.get(final_position, final_position)
        self.swaps.pop(final_position, None)
        self.remaining -= 1
        return self.pool[selected]


class FractionQuestionBank:
    """Supply arithmetic content through the existing question-generator contract.

    ``seed`` controls fixed assessment forms. ``reset(seed)`` controls practice,
    without discarding forms. An assessment is cached by its name and item count.
    Once practice starts, new form names are rejected to preserve content splits.
    Each practice action draws without replacement within an episode. Repeating
    the episode seed reproduces its questions. Addition and subtraction alternate
    separately for each difficulty, starting with addition.
    """

    def __init__(self, seed: int = 42):
        self._validate_seed(seed)
        self.seed = seed
        self.actions: tuple[Action, ...] = tuple(
            (topic, level) for topic in TOPICS for level in DIFFICULTIES
        )
        supported = {"fraction_add_subtract", "fraction_multiply", "fraction_divide"}
        if set(TOPICS) != supported or tuple(DIFFICULTIES) != ("easy", "medium", "hard"):
            raise ValueError("FractionQuestionBank requires the three configured fraction skills and difficulty levels.")
        self._forms: dict[str, tuple[int, tuple[Question, ...]]] = {}
        self._reserved_content: set[str] = set()
        self._practice_pools: dict[tuple[str, str, str], tuple[_Item, ...]] = {}
        self._practice_started = False
        self.reset(seed)

    @staticmethod
    def _validate_seed(seed: int) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("Question-bank seeds must be integers.")

    @staticmethod
    def _operators(topic: str) -> tuple[str, ...]:
        if topic == "fraction_add_subtract":
            return "+", "-"
        return ("*",) if topic == "fraction_multiply" else ("/",)

    @staticmethod
    def _question(item: _Item, identifier: str, topic: str, difficulty: str) -> Question:
        return Question(identifier, topic, difficulty, item.text, str(item.answer))

    def reset(self, seed: int) -> None:
        self._validate_seed(seed)
        self._practice_seed = seed
        self._next_id = 0
        self._action_counts: dict[Action, int] = {}
        self._bags: dict[tuple[str, str, str], _DrawBag] = {}

    def assessment(self, form: str, items_per_action: int) -> tuple[Question, ...]:
        if not isinstance(form, str) or not form.strip():
            raise ValueError("Assessment forms need a nonempty name.")
        if not isinstance(items_per_action, int) or isinstance(items_per_action, bool) or items_per_action < 1:
            raise ValueError("Items per action must be a positive integer.")
        if form in self._forms:
            count, questions = self._forms[form]
            if count != items_per_action:
                raise ValueError("An existing form cannot be regenerated with a different item count.")
            return questions
        if self._practice_started:
            raise ValueError("Create every assessment form before drawing the first practice question.")

        # Build transactionally, so an oversized request does not reserve a
        # partially generated form or change subsequent calls.
        reserved = set(self._reserved_content)
        questions = []
        for action_index, (topic, difficulty) in enumerate(self.actions):
            operators = self._operators(topic)
            selected: dict[str, list[_Item]] = {}
            for operator_index, operator in enumerate(operators):
                count = len(range(operator_index, items_per_action, len(operators)))
                available = tuple(
                    item for item in _candidate_pool(topic, difficulty, operator)
                    if item.text not in reserved
                )
                if count > len(available):
                    raise ValueError(
                        f"Not enough distinct {topic}/{difficulty}/{operator} items for form {form!r}."
                    )
                rng = Random(f"assessment:{self.seed}:{form}:{topic}:{difficulty}:{operator}")
                selected[operator] = rng.sample(available, count)
                reserved.update(item.text for item in selected[operator])
            for item_index in range(items_per_action):
                operator = operators[item_index % len(operators)]
                item = selected[operator][item_index // len(operators)]
                fingerprint = sha256(item.text.encode("utf-8")).hexdigest()[:16]
                identifier = f"assessment:{form}:{action_index}:{item_index}:{fingerprint}"
                questions.append(self._question(item, identifier, topic, difficulty))
        result = tuple(questions)
        self._forms[form] = (items_per_action, result)
        self._reserved_content = reserved
        return result

    def get_question(self, topic: str, difficulty: str) -> Question:
        action = topic, difficulty
        if action not in self.actions:
            raise ValueError(f"Unavailable question pair: {action}")
        self._practice_started = True
        count = self._action_counts.get(action, 0)
        operators = self._operators(topic)
        operator = operators[count % len(operators)]
        key = topic, difficulty, operator
        if key not in self._practice_pools:
            self._practice_pools[key] = tuple(
                item for item in _candidate_pool(*key)
                if item.text not in self._reserved_content
            )
        if key not in self._bags:
            rng = Random(f"practice:{self._practice_seed}:{topic}:{difficulty}:{operator}")
            self._bags[key] = _DrawBag(self._practice_pools[key], rng)
        item = self._bags[key].draw()
        self._action_counts[action] = count + 1
        self._next_id += 1
        fingerprint = sha256(item.text.encode("utf-8")).hexdigest()[:16]
        identifier = f"practice:{self._practice_seed}:{self._next_id}:{fingerprint}"
        return self._question(item, identifier, topic, difficulty)

    @staticmethod
    def check_answer(question: Question, submitted) -> bool:
        """Compare exact numeric values, including unreduced equivalent fractions.

        Accept integers, Fraction values, and fraction/decimal strings. Floats,
        booleans, malformed answers, and zero denominators are rejected. No code
        is evaluated. The question need not have been registered with this bank.
        """
        if isinstance(submitted, bool) or not isinstance(submitted, (str, int, Fraction)):
            return False
        try:
            return Fraction(submitted) == Fraction(question.reference_answer)
        except (TypeError, ValueError, ZeroDivisionError, AttributeError):
            return False
