"""Define the component contracts and run one fixed-budget tutoring episode."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


# Components share these types. The generator orders difficulties from easy to hard.
Action = tuple[str, str]


@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    difficulty: str
    text: str = ""
    # Reference material for grading and audit logs; never part of Observation.
    reference_answer: str = ""


@dataclass(frozen=True)
class Response:
    correct: bool


class Student(Protocol):
    def reset(self, seed: int) -> None: ...
    def answer(self, question: Question) -> Response: ...
    def assess(self, questions: tuple[Question, ...], seed: int) -> float: ...


class QuestionGenerator(Protocol):
    actions: tuple[Action, ...]

    def reset(self, seed: int) -> None: ...
    def get_question(self, topic: str, difficulty: str) -> Question: ...


@dataclass(frozen=True)
class Observation:
    step: int
    recent_answers: tuple[tuple[bool, ...], ...]
    last_difficulties: tuple[int | None, ...]
    previous_correct: bool


@dataclass(frozen=True)
class StepRecord:
    """Record observable episode events separately from the policy observation."""

    step: int
    question_id: str
    topic: str
    difficulty: str
    correct: bool
    reward: float
    done: bool
    question_text: str = ""
    reference_answer: str = ""


class TutoringEnv:
    """Connect a student, generator, and assessments without using simulator internals."""

    def __init__(
        self,
        student: Student,
        generator: QuestionGenerator,
        pretest: tuple[Question, ...],
        posttest: tuple[Question, ...],
        practice_budget: int,
        *,
        shape_reward: bool = False,
        probe_score: Callable[[], float] | None = None,
        probe_block: bool = False,
        probe_interval: int = 3,
        probe_scale: float = 0.10,
        record_steps: bool = True,
    ):
        if practice_budget < 1:
            raise ValueError("Practice budget must be positive.")
        if probe_interval < 1 or not 0 <= probe_scale <= 1:
            raise ValueError("Probe interval must be positive and scale must be in [0, 1].")
        self.student = student
        self.generator = generator
        self.pretest = pretest
        self.posttest = posttest
        self.practice_budget = practice_budget
        self.shape_reward = shape_reward
        self.probe_score = probe_score
        self.probe_block = probe_block
        self.probe_interval = probe_interval
        self.probe_scale = probe_scale
        self.record_steps = record_steps
        self.history: list[StepRecord] = []

        # Use only the pairs the generator supports, including uneven exam scopes.
        self.actions = tuple(generator.actions)
        self.topics = tuple(dict.fromkeys(topic for topic, _ in self.actions))
        self.topic_index = {topic: index for index, topic in enumerate(self.topics)}
        self.difficulties = {
            topic: tuple(level for action_topic, level in self.actions if action_topic == topic)
            for topic in self.topics
        }

    def reset(self, seed: int, *, measure_pretest: bool = True) -> Observation:
        self.history = []
        self.student.reset(seed)
        self.generator.reset(seed + 1)
        # Assessments get their own seeds and must leave the student state unchanged.
        self.pre_score = self.student.assess(self.pretest, seed + 2) if measure_pretest else None
        self.post_score = None
        self.posttest_seed = seed + 3
        self.probe_bonus = 0.0
        if self.probe_score is not None and self.probe_block:
            self.checkpoint_score = self.probe_score()
        self.observation = Observation(
            0, tuple(() for _ in self.topics), (None,) * len(self.topics), False
        )
        return self.observation

    def step(self, action: Action) -> tuple[Observation, float, bool]:
        previous = self.observation
        if previous.step == self.practice_budget:
            raise RuntimeError("Reset before starting another episode.")
        if action not in self.actions:
            raise ValueError(f"Unavailable practice action: {action}")

        # Score only scheduled nonterminal checkpoints. In question mode, take
        # the first reading immediately before the checkpoint question.
        step = previous.step + 1
        done = step == self.practice_budget
        score_probe = self.probe_score is not None and not done and step % self.probe_interval == 0
        if score_probe:
            before = self.checkpoint_score if self.probe_block else self.probe_score()

        # Only practice answers can update familiarity.
        topic, difficulty = action
        question = self.generator.get_question(topic, difficulty)
        if (question.topic, question.difficulty) != action:
            raise ValueError("Question generator returned a question outside the requested action.")
        correct = self.student.answer(question).correct
        index = self.topic_index[topic]
        recent_answers = list(previous.recent_answers)
        recent_answers[index] = (*recent_answers[index], correct)[-3:]
        last_difficulties = list(previous.last_difficulties)
        last_difficulties[index] = self.difficulties[topic].index(difficulty)
        self.observation = Observation(
            step, tuple(recent_answers), tuple(last_difficulties), correct
        )

        # A correct answer earns 0.02. From the second consecutive correct answer,
        # subtract 0.03, so each continued correct answer has a net reward of -0.01.
        reward = 0.0
        if self.shape_reward and correct:
            reward = 0.02
            if previous.previous_correct:
                reward -= 0.03
        if score_probe:
            after = self.probe_score()
            if self.probe_block:
                self.checkpoint_score = after
            bonus = self.probe_scale * (after - before)
            self.probe_bonus += bonus
            reward += bonus
        if done:
            self.post_score = self.student.assess(self.posttest, self.posttest_seed)
            # Cancel all probe bonuses so the undiscounted episode return is preserved.
            reward += self.post_score - self.probe_bonus
        if self.record_steps:
            self.history.append(StepRecord(
                step, question.id, topic, difficulty, correct, reward, done,
                question.text, question.reference_answer,
            ))
        return self.observation, reward, done
