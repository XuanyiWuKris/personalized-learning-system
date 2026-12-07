"""Implement a fixed curriculum, a recent-accuracy heuristic, and tabular Q-learning."""

from collections import defaultdict
from random import Random

from tutoring import Action, Observation


class FixedCurriculum:
    def __init__(self, actions: tuple[Action, ...]):
        # Interleave topics at each difficulty and cycle after the hardest questions.
        topics = tuple(dict.fromkeys(topic for topic, _ in actions))
        by_topic = [tuple(action for action in actions if action[0] == topic) for topic in topics]
        self.sequence = tuple(
            choices[level]
            for level in range(max(map(len, by_topic)))
            for choices in by_topic
            if level < len(choices)
        )

    def choose(self, observation: Observation) -> Action:
        return self.sequence[observation.step % len(self.sequence)]


class RecentAccuracy:
    def __init__(self, difficulties: dict[str, tuple[str, ...]]):
        self.topics = tuple(difficulties)
        self.difficulties = difficulties

    def choose(self, observation: Observation) -> Action:
        # Try each topic, then prioritize the lowest accuracy over its last three answers.
        accuracy = [sum(answers) / len(answers) if answers else -1
                    for answers in observation.recent_answers]
        index = min(range(len(self.topics)), key=accuracy.__getitem__)
        topic = self.topics[index]
        levels = self.difficulties[topic]
        previous_level = observation.last_difficulties[index]
        if previous_level is None:
            return topic, levels[len(levels) // 2]
        level = previous_level + (1 if observation.recent_answers[index][-1] else -1)
        return topic, levels[max(0, min(level, len(levels) - 1))]


class QLearning:
    def __init__(self, actions: tuple[Action, ...], seed: int, shape_reward: bool):
        self.actions = actions
        self.action_index = {action: index for index, action in enumerate(actions)}
        self.rng = Random(seed)
        self.shape_reward = shape_reward
        self.q = defaultdict(lambda: [0.0] * len(actions))

    def state(self, observation: Observation) -> tuple:
        # Keep the table small using only the latest (difficulty, correctness) for each topic.
        latest = tuple(
            (level, answers[-1]) if answers else None
            for level, answers in zip(observation.last_difficulties, observation.recent_answers)
        )
        streak = observation.previous_correct if self.shape_reward else False
        return observation.step, latest, streak

    def choose(self, observation: Observation, epsilon: float = 0.0) -> Action:
        if epsilon > 0 and self.rng.random() < epsilon:
            return self.rng.choice(self.actions)

        # Greedy evaluation uses a deterministic tie break and leaves the table unchanged.
        values = self.q.get(self.state(observation))
        if values is None:
            return self.actions[0]
        if epsilon > 0:
            best = max(values)
            return self.rng.choice([action for action, value in zip(self.actions, values) if value == best])
        return self.actions[max(range(len(values)), key=values.__getitem__)]

    def update(
        self, observation: Observation, action: Action, reward: float,
        next_observation: Observation, done: bool,
    ) -> None:
        # An undiscounted return gives the final assessment equal weight at each step.
        target = reward if done else reward + max(self.q[self.state(next_observation)])
        values = self.q[self.state(observation)]
        index = self.action_index[action]
        values[index] += 0.10 * (target - values[index])
