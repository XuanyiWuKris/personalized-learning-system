"""Keep fixed profile templates and the original simulator as regression baselines.

The profile parameters and learning rule are modeling assumptions, not estimates
from real students. Main entry points use student.StudentSimulator, which samples
individuals within these profile labels. Assessments never teach.
"""

import math
from random import Random

from config import DIFFICULTIES, TOPICS
from tutoring import Question, Response


# Cross the weak skill with learning speed, keeping initial knowledge unchanged
# between the slow and fast versions. Learning speed applies to every skill.
LEARNING_RATES = {"slow": 0.14, "fast": 0.28}
PROFILES = {
    f"{weak_topic} support ({pace})": {
        topic: (0.22 if topic == weak_topic else 0.66, learning_rate)
        for topic in TOPICS
    }
    for weak_topic in TOPICS
    for pace, learning_rate in LEARNING_RATES.items()
}
PROFILE_METADATA = {
    f"{weak_topic} support ({pace})": {"weak_topic": weak_topic, "pace": pace}
    for weak_topic in TOPICS
    for pace in LEARNING_RATES
}


def _labels(values, name: str) -> tuple[str, ...]:
    labels = tuple(values)
    if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError(f"{name} must contain nonempty string labels.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{name} must contain unique labels.")
    return labels


class MockQuestionBank:
    """Supply distinct practice IDs and balanced assessment forms."""

    def __init__(self, topics=TOPICS, difficulties=DIFFICULTIES):
        topics = _labels(topics, "Topics")
        difficulties = _labels(difficulties, "Difficulties")
        self.actions = tuple((topic, level) for topic in topics for level in difficulties)
        self.next_id = 0

    def reset(self, seed: int) -> None:
        self.next_id = 0

    def get_question(self, topic: str, difficulty: str) -> Question:
        if (topic, difficulty) not in self.actions:
            raise ValueError(f"Unavailable question pair: {(topic, difficulty)}")
        self.next_id += 1
        return Question(f"practice:{self.next_id}", topic, difficulty)

    def assessment(self, form: str, items_per_action: int) -> tuple[Question, ...]:
        if not isinstance(form, str) or not form.strip():
            raise ValueError("Assessment form must have a nonempty name.")
        if not isinstance(items_per_action, int) or isinstance(items_per_action, bool) or items_per_action < 1:
            raise ValueError("Items per action must be a positive integer.")
        return tuple(
            Question(f"{form}:{index}:{item}", topic, difficulty)
            for index, (topic, difficulty) in enumerate(self.actions)
            for item in range(items_per_action)
        )


class MockStudent:
    """Sample answers and learn most from questions near the student's current level."""

    def __init__(self, profile: dict[str, tuple[float, float]], difficulties=DIFFICULTIES):
        _labels(profile, "Profile topics")
        self.profile = {}
        for topic, values in profile.items():
            try:
                starting_mastery, learning_rate = values
            except (TypeError, ValueError) as error:
                raise ValueError("Each profile value must be a (mastery, learning rate) pair.") from error
            if any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   or not 0 <= value <= 1 for value in (starting_mastery, learning_rate)):
                raise ValueError("Mastery and learning rate must be finite numbers in [0, 1].")
            self.profile[topic] = (starting_mastery, learning_rate)
        difficulties = _labels(difficulties, "Difficulties")
        self.challenge = {
            level: (index + 1) / (len(difficulties) + 1)
            for index, level in enumerate(difficulties)
        }

    def reset(self, seed: int) -> None:
        self.mastery = {topic: starting_mastery for topic, (starting_mastery, _) in self.profile.items()}
        self.rng = Random(seed)

    def probability_correct(self, topic: str, difficulty: str) -> float:
        if topic not in self.profile or difficulty not in self.challenge:
            raise ValueError(f"Question is outside the student's scope: {(topic, difficulty)}")
        difference = self.mastery[topic] - self.challenge[difficulty]
        return 1 / (1 + math.exp(-difference / 0.15))

    def answer(self, question: Question) -> Response:
        topic, difficulty = question.topic, question.difficulty
        correct = self.rng.random() < self.probability_correct(topic, difficulty)
        mastery = self.mastery[topic]
        learning_rate = self.profile[topic][1]

        # Assume feedback after every practice question. Growth peaks at a slight challenge.
        gap = (self.challenge[difficulty] - mastery - 0.08) / 0.20
        self.mastery[topic] += learning_rate * (1 - mastery) * math.exp(-0.5 * gap**2)
        return Response(correct)

    def assess(self, questions: tuple[Question, ...], seed: int) -> float:
        if not questions:
            raise ValueError("Assessment must contain at least one question.")
        # Use a separate RNG so assessment leaves both mastery and practice draws intact.
        rng = Random(seed)
        probabilities = {
            pair: self.probability_correct(*pair)
            for pair in {(question.topic, question.difficulty) for question in questions}
        }
        return sum(
            rng.random() < probabilities[question.topic, question.difficulty]
            for question in questions
        ) / len(questions)

    def expected_score(self, questions: tuple[Question, ...]) -> float:
        """Average the probe items' correctness probabilities without drawing answers."""
        if not questions:
            raise ValueError("Expected-score assessment must contain at least one question.")
        return sum(self.probability_correct(q.topic, q.difficulty) for q in questions) / len(questions)
