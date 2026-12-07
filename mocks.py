"""Provide a synthetic question bank, student profiles, and held-out assessments."""

import math
from random import Random

from tutoring import Question, Response


# Values give the mock a numeric scale. The tutoring loop only sees the labels.
TOPICS = ("algebra", "geometry")
DIFFICULTIES = ("easy", "medium", "hard")
PROFILES = {
    "algebra support": {"algebra": (0.22, 0.36), "geometry": (0.66, 0.14)},
    "geometry support": {"algebra": (0.66, 0.14), "geometry": (0.22, 0.36)},
}


class MockQuestionBank:
    """Supply distinct practice IDs and balanced assessment forms."""

    def __init__(self, topics=TOPICS, difficulties=DIFFICULTIES):
        self.actions = tuple((topic, level) for topic in topics for level in difficulties)

    def reset(self, seed: int) -> None:
        self.next_id = 0

    def get_question(self, topic: str, difficulty: str) -> Question:
        self.next_id += 1
        return Question(f"practice:{self.next_id}", topic, difficulty)

    def assessment(self, form: str, items_per_action: int) -> tuple[Question, ...]:
        return tuple(
            Question(f"{form}:{index}:{item}", topic, difficulty)
            for index, (topic, difficulty) in enumerate(self.actions)
            for item in range(items_per_action)
        )


class MockStudent:
    """Sample answers and learn most from questions near the student's current level."""

    def __init__(self, profile: dict[str, tuple[float, float]], difficulties=DIFFICULTIES):
        self.profile = profile
        self.challenge = {
            level: (index + 1) / (len(difficulties) + 1)
            for index, level in enumerate(difficulties)
        }

    def reset(self, seed: int) -> None:
        self.mastery = {topic: starting_mastery for topic, (starting_mastery, _) in self.profile.items()}
        self.rng = Random(seed)

    def probability_correct(self, topic: str, difficulty: str) -> float:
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
        return sum(self.probability_correct(q.topic, q.difficulty) for q in questions) / len(questions)
