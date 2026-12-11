"""Verify sampled-student pairing and recoverable calibration diagnostics."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from config import TOPICS
from mocks import PROFILE_METADATA


class StudentCalibrationTests(unittest.TestCase):
    def read_csv(self, path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def run_command(self, arguments):
        return subprocess.run(
            [sys.executable, "-B", "calibrate.py", *arguments],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=60,
        )

    @staticmethod
    def trajectory_key(row):
        return row["student_id"], int(row["budget"]), row["policy"], float(row["learning_scale"])

    @staticmethod
    def summary_key(row):
        return float(row["learning_scale"]), int(row["budget"]), row["policy"], row["profile"]

    def test_calibration_pairs_real_individuals_and_exports_recoverable_trajectories(self):
        with TemporaryDirectory(prefix="student-calibration-tests-") as temporary:
            output_dir = Path(temporary) / "new_run"
            arguments = [
                "--students", "2", "--learning-scales", "1",
                "--output-dir", str(output_dir),
            ]
            result = self.run_command(arguments)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["status"], "complete")
            self.assertEqual(config["split"], "validation")
            self.assertEqual(config["students_per_profile"], 2)
            self.assertEqual(config["budgets"], [9, 18, 27])
            self.assertEqual(config["learning_scales"], [1.0])
            self.assertEqual(config["no_learning_control_scale"], 0.0)
            self.assertEqual(config["student_rows"], 12)
            self.assertEqual(config["episode_rows"], 144)
            self.assertEqual(config["diagnostic_rows"], 2592)

            students = self.read_csv(output_dir / "students.csv")
            episodes = self.read_csv(output_dir / "episodes.csv")
            diagnostics = self.read_csv(output_dir / "diagnostics.csv")
            summaries = self.read_csv(output_dir / "summary.csv")
            self.assertEqual((len(students), len(episodes), len(diagnostics), len(summaries)),
                             (12, 144, 2592, 72))
            by_id = {row["student_id"]: row for row in students}
            self.assertEqual(len(by_id), 12)
            by_profile = defaultdict(list)
            pace_pairs = defaultdict(dict)
            for student in students:
                self.assertEqual(student["split"], "validation")
                self.assertIn(student["profile"], PROFILE_METADATA)
                initial = json.loads(student["initial_mastery"])
                rates = json.loads(student["learning_rates"])
                self.assertEqual(set(initial), set(TOPICS))
                self.assertEqual(set(rates), set(TOPICS))
                self.assertTrue(all(0 <= value <= 1 for value in (*initial.values(), *rates.values())))
                metadata = PROFILE_METADATA[student["profile"]]
                self.assertEqual(min(initial, key=initial.get), metadata["weak_topic"])
                pace_pairs[metadata["weak_topic"], student["student_seed"]][metadata["pace"]] = student
                by_profile[student["profile"]].append(student)
            self.assertEqual(len(pace_pairs), 6)
            for pair in pace_pairs.values():
                self.assertEqual(set(pair), {"slow", "fast"})
                self.assertEqual(json.loads(pair["slow"]["initial_mastery"]),
                                 json.loads(pair["fast"]["initial_mastery"]))
                slow_rates = json.loads(pair["slow"]["learning_rates"])
                fast_rates = json.loads(pair["fast"]["learning_rates"])
                self.assertTrue(all(fast_rates[topic] > slow_rates[topic] for topic in TOPICS))
            for individuals in by_profile.values():
                self.assertEqual({int(row["student_index"]) for row in individuals}, {0, 1})
                self.assertNotEqual(individuals[0]["initial_mastery"], individuals[1]["initial_mastery"])
                self.assertNotEqual(individuals[0]["learning_rates"], individuals[1]["learning_rates"])

            diagnostic_groups = defaultdict(list)
            for row in diagnostics:
                self.assertIn(row["student_id"], by_id)
                self.assertEqual(row["split"], "validation")
                self.assertIn(row["correct"], ("0", "1"))
                self.assertTrue(0 <= float(row["probability_correct"]) <= 1)
                self.assertTrue(row["question_id"])
                diagnostic_groups[self.trajectory_key(row)].append(row)
            self.assertEqual(len(diagnostic_groups), 144)

            episode_groups = defaultdict(list)
            pre_scores = defaultdict(set)
            expected_pre_scores = defaultdict(set)
            for episode in episodes:
                identity = by_id[episode["student_id"]]
                for field in ("profile", "split", "student_index", "student_seed", "initial_mastery", "learning_rates"):
                    self.assertEqual(episode[field], identity[field])
                pre_scores[episode["student_id"]].add(episode["pre_score"])
                expected_pre_scores[episode["student_id"]].add(episode["expected_pre_score"])
                initial = json.loads(episode["initial_mastery"])
                final = json.loads(episode["final_mastery"])
                self.assertTrue(all(0 <= value <= 1 for value in final.values()))
                pre, post = float(episode["pre_score"]), float(episode["post_score"])
                expected_pre = float(episode["expected_pre_score"])
                expected_post = float(episode["expected_post_score"])
                self.assertTrue(all(0 <= value <= 1 for value in (pre, post, expected_pre, expected_post)))
                self.assertAlmostEqual(float(episode["gain"]), post - pre)
                self.assertAlmostEqual(float(episode["expected_gain"]), expected_post - expected_pre)
                self.assertAlmostEqual(float(episode["mean_learning_rate"]),
                                       mean(json.loads(episode["learning_rates"]).values()))
                no_learning = float(episode["learning_scale"]) == 0
                if no_learning:
                    self.assertEqual(episode["policy"], "Fixed curriculum (no learning)")
                    self.assertEqual(float(episode["expected_gain"]), 0)
                    self.assertEqual(initial, final)
                else:
                    self.assertGreater(float(episode["expected_gain"]), 0)

                trajectory = diagnostic_groups[self.trajectory_key(episode)]
                budget = int(episode["budget"])
                self.assertEqual([int(row["step"]) for row in trajectory], list(range(1, budget + 1)))
                previous_mastery = initial
                for row in trajectory:
                    for field in ("profile", "split", "student_seed"):
                        self.assertEqual(row[field], episode[field])
                    before = json.loads(row["mastery_before"])
                    after = json.loads(row["mastery_after"])
                    self.assertEqual(before, previous_mastery)
                    self.assertEqual(set(after), set(TOPICS))
                    self.assertTrue(all(0 <= value <= 1 for value in after.values()))
                    self.assertAlmostEqual(float(row["learning_gain"]), after[row["topic"]] - before[row["topic"]])
                    for topic in TOPICS:
                        if topic != row["topic"]:
                            self.assertEqual(before[topic], after[topic])
                    if no_learning:
                        self.assertEqual(before, after)
                        self.assertEqual(float(row["learning_gain"]), 0)
                    previous_mastery = after
                self.assertEqual(previous_mastery, final)
                episode_groups[self.summary_key(episode)].append(episode)
            self.assertTrue(all(len(scores) == 1 for scores in pre_scores.values()))
            self.assertTrue(all(len(scores) == 1 for scores in expected_pre_scores.values()))

            self.assertEqual(len(episode_groups), len(summaries))
            for summary in summaries:
                group = episode_groups[self.summary_key(summary)]
                self.assertEqual(summary["split"], "validation")
                self.assertEqual(int(summary["students"]), len(group))
                self.assertEqual(len(group), 2)
                for source, target in (
                    ("expected_pre_score", "mean_expected_pre_score"),
                    ("expected_post_score", "mean_expected_post_score"),
                    ("expected_gain", "mean_expected_gain"),
                    ("pre_score", "mean_pre_score"), ("post_score", "mean_post_score"),
                    ("gain", "mean_gain"),
                ):
                    self.assertAlmostEqual(float(summary[target]), mean(float(row[source]) for row in group))
                self.assertAlmostEqual(float(summary["std_expected_gain"]),
                                       stdev(float(row["expected_gain"]) for row in group))
                self.assertAlmostEqual(float(summary["std_gain"]),
                                       stdev(float(row["gain"]) for row in group))
                self.assertAlmostEqual(float(summary["mean_gap_to_score_ceiling"]),
                                       float(summary["response_model_score_ceiling"])
                                       - float(summary["mean_expected_post_score"]))

            before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
            repeated = self.run_command(arguments)
            self.assertNotEqual(repeated.returncode, 0)
            after = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
            self.assertEqual(before, after)

    def test_invalid_calibration_options_do_not_create_result_directories(self):
        with TemporaryDirectory(prefix="student-calibration-options-") as temporary:
            for index, options in enumerate((
                ("--students", "0"), ("--learning-scales", "0"),
                ("--learning-scales", "nan"), ("--budgets", "9", "9"),
            )):
                with self.subTest(options=options):
                    output_dir = Path(temporary) / f"invalid-{index}"
                    result = self.run_command([*options, "--output-dir", str(output_dir)])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()
