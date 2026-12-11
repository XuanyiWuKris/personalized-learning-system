"""Regression checks for curriculum rollouts, public inputs, and matched swaps."""

import unittest

from config import PRACTICE_BUDGETS, TOPICS
from policies import FixedCurriculum
from question_bank import FractionQuestionBank
from student import StudentSimulator
from substitution import (SubstitutionPolicy, features, fit_regression, matched_students,
                          replay, rollout_targets, trajectory)
from tutoring import Observation


class SubstitutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = FractionQuestionBank(42)
        cls.forms = {form: cls.bank.assessment(form, 1 if form == "training" else 12)
                     for form in ("pre", "training", "test")}
        cls.items = cls.forms["training"]
        cls.params = matched_students(7, "test")[TOPICS[0], "slow"]

    def test_same_prefix_and_fixed_suffix(self):
        # Independently replay from reset for each label and check the live prefix is untouched.
        student = StudentSimulator(self.params, record_diagnostics=True)
        student.reset(17)
        student.answer(self.items[4])
        state, rng_state = student.diagnostic_state(), student.rng.getstate()
        shadow = StudentSimulator(self.params)
        shadow.reset(99)
        suffix = (self.items[1], self.items[6])
        labels = rollout_targets(student, shadow, self.items, suffix, 2)
        expected = []
        for candidate in self.items:
            branch = StudentSimulator(self.params)
            branch.reset(17)
            for item in (self.items[4], candidate, *suffix):
                branch.answer(item)
            expected.append(branch.expected_score(self.forms["test"]))
        for label, score in zip(labels, expected):
            self.assertAlmostEqual(label, score - expected[2])
        self.assertEqual(student.diagnostic_state(), state)
        self.assertEqual(student.rng.getstate(), rng_state)
        self.assertEqual(len(student.diagnostics), 1)

    def test_ridge_and_step_only_boundary(self):
        # The analytic ridge solution has intercept 2 and slope 2/3.
        weights = fit_regression([[1, -1], [1, 0], [1, 1]], [[1], [2], [3]])
        self.assertAlmostEqual(weights[0][0], 2)
        self.assertAlmostEqual(weights[0][1], 2/3)
        actions = self.bank.actions
        fixed = FixedCurriculum(actions)
        weights = [[(0.0,)] * len(actions) for _ in range(2 * len(fixed.sequence))]
        weights[1][7] = (0.01,)
        policy = SubstitutionPolicy(actions, (fixed.sequence * 2), weights, False)
        for correct in (False, True):
            obs = Observation(1, ((correct,), (), ()), (1, None, None), correct)
            policy.threshold = 0
            self.assertEqual(policy.choose(obs), actions[7])
            policy.threshold = 0.01
            self.assertEqual(policy.choose(obs), fixed.sequence[1])
            self.assertEqual(len(features(obs)), 13)

    def test_matching_and_fixed_replay(self):
        cohort = matched_students(7, "test")
        fixed = FixedCurriculum(self.bank.actions)
        items = dict(zip(self.bank.actions, self.items))
        for topic in TOPICS:
            slow, fast = (cohort[topic, pace] for pace in ("slow", "fast"))
            self.assertEqual(slow.initial_mastery, fast.initial_mastery)
            self.assertLess(slow.learning_rates[topic], fast.learning_rates[topic])
            self.assertEqual(slow.learning_rates, self.params.learning_rates)
            self.assertEqual(min(slow.initial_mastery, key=slow.initial_mastery.get), topic)
            self.assertEqual(sorted(slow.initial_mastery.values()), sorted(self.params.initial_mastery.values()))
            for budget in PRACTICE_BUDGETS:
                with self.subTest(topic=topic, budget=budget):
                    actions, gain, _ = trajectory(self.bank, self.forms, slow, 7, fixed, budget)
                    self.assertEqual(actions, fixed.sequence * (budget // len(fixed.sequence)))
                    self.assertAlmostEqual(replay(slow, 7, actions, items, self.forms["test"]), gain)


if __name__ == "__main__":
    unittest.main()
