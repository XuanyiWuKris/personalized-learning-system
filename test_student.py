"""Check population sampling, student behavior, and hidden-state isolation."""

from dataclasses import asdict, fields
import json
import math
import unittest

from config import DIFFICULTIES, TOPICS
from mocks import PROFILE_METADATA, PROFILES, MockQuestionBank, MockStudent
from student import (
    DynamicsConfig, PopulationConfig, StudentParameters, StudentSimulator,
    sample_parameters,
)
from tutoring import Observation, Question, TutoringEnv


def fixed_parameters(mastery=0.4, rate=0.14):
    return StudentParameters.from_profile(
        {topic: (mastery, rate) for topic in TOPICS}, profile_name="test fixture",
    )


def questions(repetitions=2):
    return tuple(
        Question(f"fixture:{index}:{topic}:{level}", topic, level)
        for index in range(repetitions)
        for level in DIFFICULTIES
        for topic in TOPICS
    )


class StudentPopulationTests(unittest.TestCase):
    def test_parameter_samples_replay_and_use_distinct_split_namespaces(self):
        name = next(iter(PROFILES))
        first = sample_parameters(name, seed=123, split="train")
        replay = sample_parameters(name, seed=123, split="train")
        self.assertEqual(first.to_dict(), replay.to_dict())
        samples = [sample_parameters(name, seed=123, split=split)
                   for split in ("train", "validation", "test")]
        self.assertEqual(len({sample.student_id for sample in samples}), 3)
        self.assertEqual(len({tuple(sample.initial_mastery.values()) for sample in samples}), 3)
        self.assertEqual(len({tuple(sample.learning_rates.values()) for sample in samples}), 3)
        self.assertEqual({sample.split for sample in samples}, {"train", "validation", "test"})

    def test_population_contains_different_individuals_within_one_profile(self):
        name = next(iter(PROFILES))
        population = PopulationConfig()
        samples = [sample_parameters(name, seed=seed, split="validation") for seed in range(12)]
        self.assertEqual(len({sample.student_id for sample in samples}), len(samples))
        self.assertGreater(len({tuple(sample.initial_mastery.values()) for sample in samples}), 1)
        self.assertGreater(len({tuple(sample.learning_rates.values()) for sample in samples}), 1)
        weak = PROFILE_METADATA[name]["weak_topic"]
        for sample in samples:
            for topic, value in sample.initial_mastery.items():
                lower, upper = (population.weak_mastery_range if topic == weak
                                else population.strong_mastery_range)
                self.assertGreaterEqual(value, lower)
                self.assertLessEqual(value, upper)
            self.assertEqual(len(set(sample.learning_rates.values())), 1)

    def test_fast_and_slow_share_starting_knowledge_but_differ_in_pace(self):
        for weak_topic in TOPICS:
            names = {
                metadata["pace"]: name for name, metadata in PROFILE_METADATA.items()
                if metadata["weak_topic"] == weak_topic
            }
            for seed in (0, 17, 302):
                with self.subTest(weak_topic=weak_topic, seed=seed):
                    slow = sample_parameters(names["slow"], seed, "validation")
                    fast = sample_parameters(names["fast"], seed, "validation")
                    self.assertEqual(dict(slow.initial_mastery), dict(fast.initial_mastery))
                    self.assertEqual(min(slow.initial_mastery, key=slow.initial_mastery.get), weak_topic)
                    self.assertTrue(all(fast.learning_rates[topic] > slow.learning_rates[topic]
                                        for topic in TOPICS))

    def test_parameters_defend_against_mutation_and_export_plain_json(self):
        mastery = {topic: 0.3 for topic in TOPICS}
        rates = {topic: 0.2 for topic in TOPICS}
        parameters = StudentParameters(mastery, rates)
        mastery[TOPICS[0]] = 0.99
        rates[TOPICS[0]] = 0.99
        self.assertEqual(parameters.initial_mastery[TOPICS[0]], 0.3)
        self.assertEqual(parameters.learning_rates[TOPICS[0]], 0.2)
        with self.assertRaises(TypeError):
            parameters.initial_mastery[TOPICS[0]] = 0.99
        with self.assertRaises(TypeError):
            parameters.learning_rates[TOPICS[0]] = 0.99
        exported = parameters.to_dict()
        json.dumps(exported, allow_nan=False)
        exported["initial_mastery"][TOPICS[0]] = 0.99
        self.assertEqual(parameters.initial_mastery[TOPICS[0]], 0.3)
        json.dumps(DynamicsConfig().to_dict(), allow_nan=False)
        json.dumps(PopulationConfig().to_dict(), allow_nan=False)


class StudentBehaviorTests(unittest.TestCase):
    def test_population_student_reset_replays_individual_and_answers(self):
        name = next(iter(PROFILES))
        student = StudentSimulator(name, split="validation", record_diagnostics=True)
        student.reset(829)
        original_parameters = student.parameters.to_dict()
        original_answers = [student.answer(question).correct for question in questions()]
        original_mastery = dict(student.mastery)
        original_diagnostics = [record.to_dict() for record in student.diagnostics]
        student.reset(829)
        self.assertEqual(student.diagnostics, [])
        self.assertEqual(student.parameters.to_dict(), original_parameters)
        self.assertEqual([student.answer(question).correct for question in questions()], original_answers)
        self.assertEqual(student.mastery, original_mastery)
        self.assertEqual([record.to_dict() for record in student.diagnostics], original_diagnostics)
        student.reset(830)
        self.assertNotEqual(student.parameters.to_dict(), original_parameters)

    def test_probability_increases_with_mastery_and_decreases_with_difficulty(self):
        student = StudentSimulator(fixed_parameters())
        student.reset(42)
        for topic in TOPICS:
            for level in DIFFICULTIES:
                probabilities = []
                for mastery in (0.0, 0.2, 0.5, 0.8, 1.0):
                    student.mastery[topic] = mastery
                    probability = student.probability_correct(topic, level)
                    self.assertTrue(math.isfinite(probability))
                    self.assertGreaterEqual(probability, 0)
                    self.assertLessEqual(probability, 1)
                    probabilities.append(probability)
                self.assertTrue(all(first < second for first, second in zip(probabilities, probabilities[1:])))
            student.mastery[topic] = 0.5
            easy, medium, hard = [student.probability_correct(topic, level) for level in DIFFICULTIES]
            self.assertGreater(easy, medium)
            self.assertGreater(medium, hard)

    def test_practice_updates_only_targeted_skill_and_keeps_mastery_bounded(self):
        student = StudentSimulator(fixed_parameters(), record_diagnostics=True)
        student.reset(51)
        unchanged = {topic: student.mastery[topic] for topic in TOPICS[1:]}
        for index in range(100):
            before = student.mastery[TOPICS[0]]
            student.answer(Question(f"target:{index}", TOPICS[0], DIFFICULTIES[index % 3]))
            self.assertGreaterEqual(student.mastery[TOPICS[0]], before)
            for mastery in student.mastery.values():
                self.assertTrue(math.isfinite(mastery))
                self.assertGreaterEqual(mastery, 0)
                self.assertLessEqual(mastery, 1)
        self.assertEqual({topic: student.mastery[topic] for topic in TOPICS[1:]}, unchanged)
        self.assertGreater(student.mastery[TOPICS[0]], 0.4)

    def test_same_questions_teach_faster_students_more_from_the_same_start(self):
        slow = StudentSimulator(fixed_parameters(mastery=0.3, rate=0.10))
        fast = StudentSimulator(fixed_parameters(mastery=0.3, rate=0.20))
        slow.reset(71)
        fast.reset(71)
        for question in questions(repetitions=2):
            slow.answer(question)
            fast.answer(question)
        self.assertTrue(all(fast.mastery[topic] > slow.mastery[topic] for topic in TOPICS))

    def test_feedback_can_teach_after_both_correct_and_incorrect_responses(self):
        outcomes = {}
        for seed in range(30):
            student = StudentSimulator(fixed_parameters())
            student.reset(seed)
            response = student.answer(Question("feedback", TOPICS[0], "medium"))
            outcomes[response.correct] = dict(student.mastery)
            if len(outcomes) == 2:
                break
        self.assertEqual(set(outcomes), {False, True})
        self.assertEqual(outcomes[False], outcomes[True])
        self.assertGreater(outcomes[False][TOPICS[0]], 0.4)

    def test_no_learning_control_and_fully_mastered_students_do_not_drift(self):
        for parameters, dynamics in (
            (fixed_parameters(), DynamicsConfig(learning_scale=0)),
            (fixed_parameters(mastery=1), DynamicsConfig()),
        ):
            student = StudentSimulator(parameters, dynamics=dynamics)
            student.reset(212)
            before = dict(student.mastery)
            for question in questions(repetitions=4):
                student.answer(question)
            self.assertEqual(student.mastery, before)
        aggressive = StudentSimulator(fixed_parameters(rate=1), dynamics=DynamicsConfig(learning_scale=100))
        aggressive.reset(3)
        for question in questions(repetitions=4):
            aggressive.answer(question)
        self.assertTrue(all(0 <= value <= 1 for value in aggressive.mastery.values()))

    def test_assessment_and_expected_score_do_not_change_any_practice_state(self):
        student = StudentSimulator(next(iter(PROFILES)), split="validation", record_diagnostics=True)
        student.reset(85)
        student.answer(questions()[0])
        before_mastery = dict(student.mastery)
        before_rng = student.rng.getstate()
        before_parameters = student.parameters.to_dict()
        before_diagnostics = [record.to_dict() for record in student.diagnostics]
        score = student.assess(questions(), 994)
        self.assertEqual(score, student.assess(questions(), 994))
        expected = student.expected_score(questions())
        self.assertTrue(0 <= score <= 1 and 0 <= expected <= 1)
        self.assertEqual(student.mastery, before_mastery)
        self.assertEqual(student.rng.getstate(), before_rng)
        self.assertEqual(student.parameters.to_dict(), before_parameters)
        self.assertEqual([record.to_dict() for record in student.diagnostics], before_diagnostics)

    def test_diagnostics_are_exact_snapshots_and_do_not_change_the_trajectory(self):
        observed = StudentSimulator(next(iter(PROFILES)), split="validation", record_diagnostics=True)
        unobserved = StudentSimulator(next(iter(PROFILES)), split="validation", record_diagnostics=False)
        observed.reset(616)
        unobserved.reset(616)
        self.assertEqual(observed.parameters.to_dict(), unobserved.parameters.to_dict())
        for index, question in enumerate(questions(), start=1):
            before = dict(observed.mastery)
            probability = observed.probability_correct(question.topic, question.difficulty)
            response = observed.answer(question)
            self.assertEqual(response, unobserved.answer(question))
            self.assertEqual(observed.mastery, unobserved.mastery)
            record = observed.diagnostics[-1].to_dict()
            self.assertEqual(record["step"], index)
            self.assertEqual(record["question_id"], question.id)
            self.assertEqual(record["probability_correct"], probability)
            self.assertEqual(record["correct"], response.correct)
            self.assertEqual(record["mastery_before"], before)
            self.assertEqual(record["mastery_after"], observed.mastery)
            self.assertAlmostEqual(record["learning_gain"], observed.mastery[question.topic] - before[question.topic])
            json.dumps(record, allow_nan=False)
        self.assertEqual(unobserved.diagnostics, [])
        snapshot = observed.diagnostics[0].to_dict()
        snapshot["mastery_after"][TOPICS[0]] = -1
        self.assertGreaterEqual(observed.diagnostics[0].to_dict()["mastery_after"][TOPICS[0]], 0)
        observed.reset(616)
        self.assertEqual(observed.diagnostics, [])

    def test_fixed_parameters_preserve_the_original_simulator_as_a_regression_baseline(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                parameters = StudentParameters.from_profile(profile, profile_name=name)
                modern = StudentSimulator(parameters)
                original = MockStudent(profile)
                modern.reset(972)
                original.reset(972)
                self.assertAlmostEqual(modern.assess(questions(), 110), original.assess(questions(), 110))
                for question in questions(repetitions=3):
                    self.assertEqual(modern.answer(question), original.answer(question))
                    for topic in TOPICS:
                        self.assertAlmostEqual(modern.mastery[topic], original.mastery[topic])
                self.assertAlmostEqual(modern.expected_score(questions()), original.expected_score(questions()))
                self.assertEqual(modern.assess(questions(), 111), original.assess(questions(), 111))

    def test_empirical_correctness_agrees_with_its_probability_without_learning(self):
        student = StudentSimulator(fixed_parameters(mastery=0.5), dynamics=DynamicsConfig(learning_scale=0))
        student.reset(9021)
        count = 10_000
        for level in DIFFICULTIES:
            question = Question(f"calibration:{level}", TOPICS[0], level)
            expected = student.probability_correct(question.topic, question.difficulty)
            observed = sum(student.answer(question).correct for _ in range(count)) / count
            self.assertAlmostEqual(observed, expected, delta=0.025)
        self.assertEqual(student.mastery, dict(student.parameters.initial_mastery))

    def test_policy_observation_contains_no_hidden_student_diagnostics(self):
        bank = MockQuestionBank()
        student = StudentSimulator(next(iter(PROFILES)), split="validation", record_diagnostics=True)
        form = bank.assessment("isolation", items_per_action=2)
        env = TutoringEnv(student, bank, form, form, practice_budget=18)
        observation = env.reset(481)
        observation, _, _ = env.step(env.actions[0])
        forbidden = {
            "mastery", "initial_mastery", "learning_rates", "student_id", "profile",
            "profile_name", "parameters", "probability_correct", "reference_answer", "diagnostics",
        }
        self.assertTrue(forbidden.isdisjoint(field.name for field in fields(Observation)))
        self.assertTrue(forbidden.isdisjoint(asdict(observation)))
        self.assertTrue(student.diagnostics)


class StudentValidationTests(unittest.TestCase):
    def test_invalid_dynamics_and_population_ranges_are_rejected(self):
        for options in (
            {"response_temperature": 0}, {"response_temperature": float("nan")},
            {"learning_width": 0}, {"learning_width": -0.1},
            {"learning_offset": float("inf")}, {"learning_scale": -1},
            {"learning_scale": float("nan")},
            {"difficulty_values": (("easy", 0.5), ("medium", 0.4), ("hard", 0.75))},
            {"difficulty_values": (("easy", -0.1), ("medium", 0.5), ("hard", 0.75))},
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                DynamicsConfig(**options)
        for options in (
            {"weak_mastery_range": (0.4, 0.2)},
            {"strong_mastery_range": (0.5, 1.1)},
            {"slow_rate_range": (-0.1, 0.2)},
            {"fast_rate_range": (0.2, float("nan"))},
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                PopulationConfig(**options)

    def test_invalid_parameters_profiles_and_splits_are_rejected(self):
        for mastery, rate in ((-0.1, 0.2), (1.1, 0.2), (float("nan"), 0.2),
                              (0.3, -0.1), (0.3, 1.1), (0.3, float("inf"))):
            with self.subTest(mastery=mastery, rate=rate), self.assertRaises((ValueError, TypeError)):
                fixed_parameters(mastery, rate)
        with self.assertRaises((ValueError, TypeError)):
            StudentParameters({TOPICS[0]: 0.3}, {TOPICS[1]: 0.2})
        for split in ("", "training", "unknown"):
            with self.subTest(split=split), self.assertRaises((ValueError, TypeError)):
                sample_parameters(next(iter(PROFILES)), 1, split)
        with self.assertRaises((ValueError, TypeError)):
            sample_parameters("unknown profile", 1, "train")
        for seed in (True, 1.5, None):
            with self.subTest(seed=seed), self.assertRaises((ValueError, TypeError)):
                sample_parameters(next(iter(PROFILES)), seed, "train")

    def test_invalid_question_does_not_consume_a_practice_attempt(self):
        student = StudentSimulator(fixed_parameters(), record_diagnostics=True)
        student.reset(120)
        before = (dict(student.mastery), student.rng.getstate())
        for question in (
            Question("invalid-topic", "not-in-profile", "easy"),
            Question("invalid-difficulty", TOPICS[0], "impossible"),
        ):
            with self.assertRaises((ValueError, TypeError)):
                student.answer(question)
            self.assertEqual(student.mastery, before[0])
            self.assertEqual(student.rng.getstate(), before[1])
            self.assertEqual(student.diagnostics, [])
        with self.assertRaises((ValueError, TypeError)):
            student.assess((), seed=1)
        with self.assertRaises((ValueError, TypeError)):
            student.expected_score(())


if __name__ == "__main__":
    unittest.main()
