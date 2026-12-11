"""Check the information boundary and promotion rule for mastery-based difficulty."""

import unittest

from config import TOPICS
from mastery_tutor import MasteryTutor
from tutoring import Observation


class SingleTopic:
    def choose(self, observation):
        return TOPICS[0], "easy"


class MasteryTutorTests(unittest.TestCase):
    def test_pace_changes_learning_update_only(self):
        slow, fast = [MasteryTutor(SingleTopic(), pace) for pace in ("slow", "fast")]
        for tutor in (slow, fast):
            tutor.reset()
        self.assertEqual(slow.states, fast.states)
        topic = TOPICS[0]
        self.assertEqual(slow.difficulty(topic), fast.difficulty(topic))
        before = [dict(s) for s in slow.states]
        for tutor in (slow, fast):
            tutor.update(topic, "medium", True)
        # First-response evidence is identical; inferred post-practice states differ.
        self.assertEqual(slow.weights, fast.weights)
        self.assertLess(slow.weights[0], 1/3)
        self.assertAlmostEqual(sum(slow.weights), 1)
        for i, old in enumerate(before):
            self.assertGreater(fast.states[i][topic], slow.states[i][topic])
            self.assertGreater(slow.states[i][topic], old[topic])
            self.assertEqual(fast.states[i][TOPICS[1]], old[TOPICS[1]])

    def test_threshold_delays_hard_only_while_uncertain(self):
        tutor = MasteryTutor(SingleTopic(), "slow", 0.70)
        tutor.reset()
        topic = TOPICS[0]
        # Two hypotheses favor hard, one favors easy. Check both sides of the gate.
        tutor.weights = [0.31, 0.345, 0.345]
        self.assertNotEqual(tutor.difficulty(topic), "hard")
        tutor.weights = [0.29, 0.355, 0.355]
        self.assertEqual(tutor.difficulty(topic), "hard")
        tutor.weights = [1, 0, 0]
        self.assertEqual(tutor.difficulty(topic), "easy")

    def test_reuse_resets_episode(self):
        tutor = MasteryTutor(SingleTopic(), "fast")
        initial = Observation(0, ((), (), ()), (None, None, None), False)
        first = tutor.choose(initial)
        tutor.choose(Observation(1, ((False,), (), ()), (1, None, None), False))
        self.assertNotEqual(tutor.weights, [1/3]*3)
        self.assertEqual(tutor.choose(initial), first)
        self.assertEqual(tutor.weights, [1/3]*3)


if __name__ == "__main__":
    unittest.main()
