"""Check simulator isolation, episode accounting, and reproducible experiment exports."""

import csv
import json
from collections import defaultdict
from functools import partial
from fractions import Fraction
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from config import DIFFICULTIES, PRACTICE_BUDGET, TOPICS
from mocks import PROFILE_METADATA, PROFILES, MockQuestionBank, MockStudent
from policies import FixedCurriculum
from student import DynamicsConfig, StudentParameters, StudentSimulator
from tutoring import Question, TutoringEnv


class StudentAndEnvironmentTests(unittest.TestCase):
    def make_environment(self, **kwargs):
        bank = MockQuestionBank()
        student = MockStudent(next(iter(PROFILES.values())))
        env = TutoringEnv(
            student,
            bank,
            bank.assessment("pretest", items_per_action=2),
            bank.assessment("posttest", items_per_action=2),
            PRACTICE_BUDGET,
            **kwargs,
        )
        return env

    def finish_episode(self, env, seed=42):
        observation = env.reset(seed)
        policy = FixedCurriculum(env.actions)
        rewards = []
        for step in range(1, env.practice_budget + 1):
            observation, reward, done = env.step(policy.choose(observation))
            self.assertEqual(observation.step, step)
            self.assertEqual(done, step == env.practice_budget)
            rewards.append(reward)
        return rewards

    def test_profile_design_separates_weakness_from_learning_speed(self):
        self.assertEqual((len(TOPICS), len(DIFFICULTIES), PRACTICE_BUDGET), (3, 3, 18))
        self.assertEqual(len(MockQuestionBank().actions), 9)
        self.assertEqual(len(PROFILES), 6)
        for weak_topic in TOPICS:
            matching = [
                profile for profile in PROFILES.values()
                if min(profile, key=lambda topic: profile[topic][0]) == weak_topic
            ]
            self.assertEqual(len(matching), 2)
            starting_states = []
            learning_speeds = []
            for profile in matching:
                self.assertEqual(set(profile), set(TOPICS))
                starting_states.append(tuple(profile[topic][0] for topic in TOPICS))
                rates = {profile[topic][1] for topic in TOPICS}
                self.assertEqual(len(rates), 1)
                learning_speeds.append(rates.pop())
            self.assertEqual(starting_states[0], starting_states[1])
            self.assertEqual(sorted(learning_speeds), [0.14, 0.28])

    def test_assessments_preserve_student_and_practice_random_stream(self):
        env = self.make_environment()
        env.reset(381)
        env.step(env.actions[0])
        student = env.student
        mastery = student.mastery.copy()
        random_state = student.rng.getstate()
        score = student.assess(env.posttest, seed=1001)
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)
        self.assertEqual(score, student.assess(env.posttest, seed=1001))
        student.expected_score(env.posttest)
        self.assertEqual(student.mastery, mastery)
        self.assertEqual(student.rng.getstate(), random_state)

    def test_budget_and_action_guards_do_not_consume_extra_practice(self):
        env = self.make_environment()
        env.reset(72)
        before = env.student.rng.getstate()
        with self.assertRaises(ValueError):
            env.step(("unavailable-topic", "easy"))
        self.assertEqual(env.observation.step, 0)
        self.assertEqual(env.student.rng.getstate(), before)
        rewards = self.finish_episode(env)
        self.assertEqual(len(env.history), 18)
        self.assertAlmostEqual(sum(rewards), env.post_score)
        mastery = env.student.mastery.copy()
        with self.assertRaises(RuntimeError):
            env.step(env.actions[0])
        self.assertEqual(env.student.mastery, mastery)

    def test_history_matches_questions_answers_and_returned_rewards(self):
        env = self.make_environment()
        observation = env.reset(106)
        reference = MockStudent(next(iter(PROFILES.values())))
        reference.reset(106)
        bank = MockQuestionBank()
        bank.reset(107)
        policy = FixedCurriculum(env.actions)
        for step in range(1, 19):
            topic, difficulty = policy.choose(observation)
            question = bank.get_question(topic, difficulty)
            expected_correct = reference.answer(question).correct
            observation, reward, done = env.step((topic, difficulty))
            record = env.history[-1]
            self.assertEqual(record.step, step)
            self.assertEqual(record.question_id, question.id)
            self.assertEqual((record.topic, record.difficulty), (topic, difficulty))
            self.assertEqual(record.correct, expected_correct)
            self.assertEqual(record.reward, reward)
            self.assertEqual(record.done, done)
        env.reset(107)
        self.assertEqual(env.history, [])
        self.assertIsNone(env.post_score)

    def test_disabling_history_does_not_change_the_episode(self):
        recorded = self.make_environment()
        unrecorded = self.make_environment(record_steps=False)
        recorded_rewards = self.finish_episode(recorded, seed=91)
        unrecorded_rewards = self.finish_episode(unrecorded, seed=91)
        self.assertEqual(recorded_rewards, unrecorded_rewards)
        self.assertEqual(recorded.observation, unrecorded.observation)
        self.assertEqual(recorded.post_score, unrecorded.post_score)
        self.assertEqual(unrecorded.history, [])

    def test_probe_rewards_preserve_terminal_return(self):
        reference = self.make_environment()
        reference_rewards = self.finish_episode(reference, seed=930)
        for block in (False, True):
            with self.subTest(probe_block=block):
                env = self.make_environment(probe_block=block, probe_interval=3)
                env.probe_score = partial(env.student.expected_score, env.posttest)
                rewards = self.finish_episode(env, seed=930)
                self.assertTrue(any(reward > 0 for reward in rewards[:-1]))
                self.assertAlmostEqual(sum(rewards), sum(reference_rewards))
                self.assertEqual(env.post_score, reference.post_score)


class ExperimentExportTests(unittest.TestCase):
    def read_csv(self, path):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def check_question(self, row):
        match = re.fullmatch(r"Compute \((\d+/\d+)\) ([+*/-]) \((\d+/\d+)\)\.", row["question_text"])
        self.assertIsNotNone(match, row["question_text"])
        left, operator, right = match.groups()
        left, right = Fraction(left), Fraction(right)
        result = {
            "+": lambda: left + right, "-": lambda: left - right,
            "*": lambda: left * right, "/": lambda: left / right,
        }[operator]()
        self.assertEqual(Fraction(row["reference_answer"]), result)
        self.assertEqual(row["reference_answer"], str(result))
        operands = tuple(sorted((left, right))) if operator in ("+", "*") else (left, right)
        return operator, operands

    def test_demo_completes_eighteen_questions_and_replays_the_logged_student(self):
        with TemporaryDirectory(prefix="fraction-demo-tests-") as temporary:
            output_dir = Path(temporary) / "demo"
            result = subprocess.run(
                [sys.executable, "-B", "demo.py", "--output-dir", str(output_dir)],
                cwd=Path(__file__).resolve().parent,
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["status"], "complete")
            self.assertEqual(config["training_episodes"], 0)
            steps = self.read_csv(output_dir / "steps.csv")
            assessments = self.read_csv(output_dir / "assessments.csv")
            episodes = self.read_csv(output_dir / "episodes.csv")
            summaries = self.read_csv(output_dir / "summary.csv")
            students = self.read_csv(output_dir / "students.csv")
            diagnostics = self.read_csv(output_dir / "diagnostics.csv")
            self.assertEqual((len(steps), len(assessments), len(episodes), len(summaries)), (18, 36, 1, 1))
            self.assertEqual((len(students), len(diagnostics)), (1, 18))
            self.assertEqual([int(row["step"]) for row in steps], list(range(1, 19)))
            self.assertEqual([row["done"] for row in steps], ["0"] * 17 + ["1"])
            self.assertEqual(config["policy"], "Mastery (fixed 50/50)")
            decisions = [line for line in result.stdout.splitlines() if line.startswith("  Decision ")]
            self.assertEqual(len(decisions), len(steps))
            for line, row in zip(decisions, steps):
                self.assertIn(row["topic"], line)
                self.assertIn("easy ", line)
                self.assertIn("medium ", line)
                self.assertIn("hard ", line)
                self.assertTrue(line.endswith("choose " + row["difficulty"]))
            contents = [self.check_question(row) for row in (*assessments, *steps)]
            self.assertEqual(len(set(contents)), 54)

            forms = defaultdict(list)
            for row in assessments:
                forms[row["form"]].append(Question(
                    row["question_id"], row["topic"], row["difficulty"],
                    row["question_text"], row["reference_answer"],
                ))
            parameters = StudentParameters(**config["student_parameters"])
            student = StudentSimulator(parameters, dynamics=DynamicsConfig(**config["student_dynamics"]),
                                       record_diagnostics=True)
            seed = config["seed"]
            student.reset(seed)
            pre_score = student.assess(tuple(forms["demo-pretest"]), seed + 2)
            for row, diagnostic in zip(steps, diagnostics):
                response = student.answer(Question(
                    row["question_id"], row["topic"], row["difficulty"],
                    row["question_text"], row["reference_answer"],
                ))
                self.assertEqual(int(row["correct"]), int(response.correct))
                self.assertEqual(diagnostic["student_id"], parameters.student_id)
                expected = student.diagnostics[-1].to_dict()
                for field in ("mastery_before", "mastery_after"):
                    self.assertEqual(json.loads(diagnostic[field]), expected[field])
                self.assertEqual(float(diagnostic["probability_correct"]), expected["probability_correct"])
            post_score = student.assess(tuple(forms["demo-posttest"]), seed + 3)
            self.assertEqual(float(episodes[0]["pre_score"]), pre_score)
            self.assertEqual(float(episodes[0]["post_score"]), post_score)
            self.assertAlmostEqual(float(episodes[0]["gain"]), post_score - pre_score)
            self.assertAlmostEqual(sum(float(row["reward"]) for row in steps), post_score)
            self.assertAlmostEqual(float(summaries[0]["mean_gain"]), post_score - pre_score)

    def test_default_benefits_and_episode_reset(self):
        from tutor_policy import default_tutor
        from tutoring import Observation

        initial = Observation(0, ((), (), ()), (None, None, None), False)
        policy = default_tutor(18)
        first = policy.choose(initial)
        initial_gains = policy.gains.copy()
        self.assertEqual(first, (TOPICS[0], "easy"))
        # Reference gain from the bundled seed-42 fit, in probability units.
        self.assertAlmostEqual(initial_gains[0], 0.07718, places=5)
        after = Observation(1, ((False,), (), ()), (0, None, None), False)
        self.assertEqual(policy.choose(after), (TOPICS[0], "medium"))
        self.assertEqual(policy.choose(initial), first)
        self.assertEqual(policy.gains, initial_gains)

    def test_cli_exports_complete_matched_episodes_and_recoverable_summaries(self):
        with TemporaryDirectory(prefix="tutoring-tests-") as temporary:
            output_dir = Path(temporary) / "new_run"
            command = [
                sys.executable, "-B", "experiment.py", "--episodes", "10",
                "--evaluation-students", "2", "--runs", "2",
                "--output-dir", str(output_dir),
            ]
            result = subprocess.run(
                command, cwd=Path(__file__).resolve().parent,
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["status"], "complete")
            for key, value in {
                "practice_budget": 18, "episodes": 10, "evaluation_students": 2,
                "runs": 2, "seed": 42,
            }.items():
                self.assertEqual(config[key], value)
            self.assertEqual(config["topics"], list(TOPICS))
            self.assertEqual(config["difficulties"], list(DIFFICULTIES))
            self.assertEqual(set(config["profiles"]), set(PROFILES))
            self.assertEqual(config["question_bank"], "FractionQuestionBank")
            self.assertIn("question_bank.py", config["source_sha256"])
            self.assertEqual(config["student_simulator"], "StudentSimulator")
            self.assertEqual(config["student_splits"], {"training": "train", "evaluation": "test"})

            steps = self.read_csv(output_dir / "steps.csv")
            episodes = self.read_csv(output_dir / "episodes.csv")
            summaries = self.read_csv(output_dir / "summary.csv")
            assessments = self.read_csv(output_dir / "assessments.csv")
            students = self.read_csv(output_dir / "students.csv")
            diagnostics = self.read_csv(output_dir / "diagnostics.csv")
            self.assertEqual(len(episodes), 96)
            self.assertEqual(len(steps), 1728)
            self.assertEqual(len(summaries), 24)
            self.assertEqual(len(assessments), 333)
            self.assertEqual(len(diagnostics), len(steps))
            student_lookup = {row["student_id"]: row for row in students}
            self.assertEqual(len(student_lookup), len(students))
            split_ids = {
                split: {row["student_id"] for row in students if row["split"] == split}
                for split in ("train", "test")
            }
            self.assertTrue(split_ids["train"])
            self.assertEqual(len(split_ids["test"]), 12)
            self.assertTrue(split_ids["train"].isdisjoint(split_ids["test"]))

            reserved = set()
            for row in assessments:
                content = self.check_question(row)
                self.assertNotIn(content, reserved)
                reserved.add(content)

            steps_by_episode = defaultdict(list)
            for row in steps:
                self.assertNotIn(self.check_question(row), reserved)
                self.assertIn((row["topic"], row["difficulty"]), MockQuestionBank().actions)
                self.assertIn(row["correct"], ("0", "1"))
                self.assertIn(row["done"], ("0", "1"))
                self.assertTrue(row["question_id"])
                steps_by_episode[row["episode_id"], row["policy"]].append(row)
            self.assertEqual(len(steps_by_episode), len(episodes))
            diagnostic_trajectories = defaultdict(list)
            for row in diagnostics:
                diagnostic_trajectories[row["episode_id"], row["policy"]].append(row)

            episodes_by_summary = defaultdict(list)
            matched_students = defaultdict(list)
            lookup = {}
            for episode in episodes:
                trajectory = steps_by_episode[episode["episode_id"], episode["policy"]]
                hidden = diagnostic_trajectories[episode["episode_id"], episode["policy"]]
                self.assertEqual([int(row["step"]) for row in trajectory], list(range(1, 19)))
                self.assertEqual([row["done"] for row in trajectory], ["0"] * 17 + ["1"])
                self.assertEqual(episode["split"], "test")
                individual = student_lookup[episode["student_id"]]
                previous_mastery = json.loads(individual["initial_mastery"])
                self.assertEqual(len(hidden), 18)
                for public, diagnostic in zip(trajectory, hidden):
                    for field in ("question_id", "step", "topic", "difficulty", "correct", "student_id"):
                        self.assertEqual(public[field], diagnostic[field])
                    self.assertEqual(json.loads(diagnostic["mastery_before"]), previous_mastery)
                    after = json.loads(diagnostic["mastery_after"])
                    target = diagnostic["topic"]
                    for topic in TOPICS:
                        self.assertTrue(0 <= after[topic] <= 1)
                        if topic != target:
                            self.assertEqual(after[topic], previous_mastery[topic])
                    self.assertAlmostEqual(float(diagnostic["learning_gain"]), after[target] - previous_mastery[target])
                    self.assertTrue(0 <= float(diagnostic["probability_correct"]) <= 1)
                    previous_mastery = after
                for row in trajectory:
                    for key in (
                        "training_seed", "student_seed", "student_index", "profile",
                        "policy", "practice_budget",
                    ):
                        self.assertEqual(row[key], episode[key])
                pre_score, post_score = float(episode["pre_score"]), float(episode["post_score"])
                self.assertAlmostEqual(float(episode["gain"]), post_score - pre_score)
                self.assertAlmostEqual(sum(float(row["reward"]) for row in trajectory),
                                       float(episode["episode_return"]))
                self.assertAlmostEqual(float(episode["episode_return"]), post_score)
                self.assertEqual(episode["practice_budget"], "18")
                self.assertIn(episode["training_seed"], ("42", "43"))
                episodes_by_summary[episode["policy"], episode["profile"]].append(episode)
                student_key = episode["training_seed"], episode["profile"], episode["student_index"]
                matched_students[student_key].append(episode)
                lookup[(*student_key, episode["policy"])] = episode

            for paired_episodes in matched_students.values():
                self.assertEqual(len(paired_episodes), 4)
                self.assertIn(config["default_policy"], {e["policy"] for e in paired_episodes})
                self.assertEqual(len({row["student_seed"] for row in paired_episodes}), 1)
                self.assertEqual(len({row["pre_score"] for row in paired_episodes}), 1)

            # A common evaluation cohort isolates training-seed variation.
            cohorts = defaultdict(set)
            matched_knowledge = defaultdict(list)
            for episode in episodes:
                cohorts[episode["training_seed"], episode["profile"]].add(episode["student_id"])
                if episode["training_seed"] == "42" and episode["policy"] == "Q-learning":
                    weak = PROFILE_METADATA[episode["profile"]]["weak_topic"]
                    matched_knowledge[weak, episode["student_index"]].append(
                        json.loads(student_lookup[episode["student_id"]]["initial_mastery"])
                    )
            for profile in PROFILES:
                self.assertEqual(cohorts["42", profile], cohorts["43", profile])
            for pair in matched_knowledge.values():
                self.assertEqual(len(pair), 2)
                self.assertEqual(pair[0], pair[1])

            self.assertEqual(len(episodes_by_summary), len(summaries))
            for summary in summaries:
                group = episodes_by_summary[summary["policy"], summary["profile"]]
                self.assertEqual(int(summary["episodes"]), len(group))
                self.assertEqual(summary["training_runs"], "2")
                self.assertEqual(summary["practice_budget"], "18")
                for source, target in (
                    ("pre_score", "mean_pre_score"), ("post_score", "mean_post_score"),
                    ("gain", "mean_gain"),
                ):
                    self.assertAlmostEqual(float(summary[target]), mean(float(row[source]) for row in group))
                gaps = []
                for episode in group:
                    reference = lookup[
                        episode["training_seed"], episode["profile"], episode["student_index"],
                        summary["reference_policy"],
                    ]
                    gaps.append(float(episode["gain"]) - float(reference["gain"]))
                self.assertAlmostEqual(float(summary["paired_gain_vs_reference"]), mean(gaps))
                by_seed = defaultdict(list)
                for episode in group:
                    by_seed[episode["training_seed"]].append(float(episode["gain"]))
                self.assertAlmostEqual(float(summary["std_gain_by_training_seed"]),
                                       stdev(mean(gains) for gains in by_seed.values()))

            # An accidental rerun must not overwrite a previously saved experiment.
            before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
            repeated = subprocess.run(
                command, cwd=Path(__file__).resolve().parent,
                capture_output=True, text=True, timeout=60,
            )
            self.assertNotEqual(repeated.returncode, 0)
            after = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
