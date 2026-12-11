"""Calibrate a sampled student population before freezing the experiment model.

Hidden mastery, exact success probabilities, and expected scores are privileged
diagnostics. They never enter a tutoring-policy observation. These runs examine
modeling assumptions, not real-student educational effectiveness or RL quality.
Use the validation split to inspect assumptions; reserve test students for final
evaluation. Do not choose assumptions according to whether an RL policy wins.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from statistics import mean, stdev
from uuid import uuid4

from config import DIFFICULTIES, FIRST_SEED, PRACTICE_BUDGETS, TOPICS
from mocks import PROFILE_METADATA, PROFILES
from policies import FixedCurriculum, RecentAccuracy
from question_bank import FractionQuestionBank
from student import DynamicsConfig, PopulationConfig, StudentSimulator
from tutoring import TutoringEnv


ASSESSMENT_ITEMS_PER_ACTION = 12
POLICY_NAMES = ("Fixed curriculum", "Random", "Recent accuracy")
NO_LEARNING_POLICY = "Fixed curriculum (no learning)"
DEFAULT_LEARNING_SCALES = (0.75, 1.0, 1.25)
STUDENT_FIELDS = (
    "student_id", "profile", "split", "student_index", "student_seed",
    "initial_mastery", "learning_rates",
)
EPISODE_FIELDS = (
    "learning_scale", "budget", "policy", "profile", "split", "student_id",
    "student_index", "student_seed", "expected_pre_score", "expected_post_score",
    "expected_gain", "pre_score", "post_score", "gain", "mean_learning_rate",
    "initial_mastery", "final_mastery", "learning_rates",
)
DIAGNOSTIC_FIELDS = (
    "learning_scale", "budget", "policy", "profile", "split", "student_id", "student_seed",
    "step", "question_id", "topic", "difficulty", "probability_correct", "correct",
    "mastery_before", "mastery_after", "learning_gain",
)
SUMMARY_FIELDS = (
    "learning_scale", "budget", "policy", "profile", "split", "students",
    "mean_expected_pre_score", "mean_expected_post_score", "mean_expected_gain",
    "std_expected_gain", "mean_pre_score", "mean_post_score", "mean_gain", "std_gain",
    "response_model_score_ceiling", "mean_gap_to_score_ceiling",
)


def new_output_directory() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(__file__).resolve().parent / "results" / f"calibration-{stamp}-{uuid4().hex[:8]}"


def score_ceiling(parameters, questions, dynamics):
    """Compute the response model's mastery=1 limit, not a budget oracle."""
    reference = StudentSimulator(parameters, split=parameters.split, dynamics=dynamics)
    reference.reset(0)
    reference.mastery = dict.fromkeys(parameters.initial_mastery, 1.0)
    return reference.expected_score(questions)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sample_std(values):
    return stdev(values) if len(values) > 1 else ""


def _validate_options(students, budgets, learning_scales, split):
    if not isinstance(students, int) or isinstance(students, bool) or students < 1:
        raise ValueError("Student count must be a positive integer.")
    if not budgets or any(not isinstance(budget, int) or isinstance(budget, bool) or budget < 1
                          for budget in budgets):
        raise ValueError("Practice budgets must be positive integers.")
    if len(set(budgets)) != len(budgets):
        raise ValueError("Practice budgets must be unique.")
    if not learning_scales or any(not math.isfinite(scale) or scale <= 0 for scale in learning_scales):
        raise ValueError("Learning scales must be finite and positive; the zero-learning control is automatic.")
    if len(set(learning_scales)) != len(learning_scales):
        raise ValueError("Learning scales must be unique.")
    if split not in ("validation", "test"):
        raise ValueError("Calibration split must be validation or test.")


def calibrate(students, seed, budgets, output_dir, *, learning_scales=DEFAULT_LEARNING_SCALES,
              split="validation", dynamics=None, population=None):
    """Compare matched individuals across budgets, policies, and learning scales."""
    budgets = tuple(budgets)
    learning_scales = tuple(learning_scales)
    _validate_options(students, budgets, learning_scales, split)
    dynamics = dynamics or DynamicsConfig()
    population = population or PopulationConfig()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "config.json"
    source_dir = Path(__file__).resolve().parent
    config = {
        "schema_version": 3, "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Student-model calibration and sensitivity; not final RL or real-student evidence.",
        "privileged_diagnostics": ["mastery", "probability_correct", "expected_score", "student_parameters"],
        "students_per_profile": students, "seed": seed, "split": split,
        "budgets": budgets, "learning_scales": learning_scales,
        "no_learning_control_scale": 0.0,
        "topics": TOPICS, "difficulties": DIFFICULTIES,
        "profile_metadata": PROFILE_METADATA,
        "population": population.to_dict(), "dynamics": dynamics.to_dict(),
        "policies": (*POLICY_NAMES, NO_LEARNING_POLICY),
        "assessment_items_per_action": ASSESSMENT_ITEMS_PER_ACTION,
        "assessment_updates_mastery": False, "question_bank": "FractionQuestionBank",
        "question_bank_seed": seed,
        "pairing": "Same student parameters and answer seed across policies, budgets, and scales; slow/fast share the sampling seed within each weak skill.",
        "score_units": "fractions; gains are post minus pre, not percentage points",
        "standard_deviation_units": "student-level variation, not variation across trained models",
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in ("calibrate.py", "config.py", "mocks.py", "student.py", "policies.py", "tutoring.py", "question_bank.py")
        },
    }

    def save_config():
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    save_config()
    # Retain only numeric score tuples for summaries, not full hidden-state traces.
    groups = defaultdict(list)
    episode_rows = diagnostic_rows = student_rows = 0
    try:
        bank = FractionQuestionBank(seed=seed)
        pretest = bank.assessment("calibration-pretest", ASSESSMENT_ITEMS_PER_ACTION)
        posttest = bank.assessment("calibration-posttest", ASSESSMENT_ITEMS_PER_ACTION)
        weak_seeds = {
            topic: Random(f"calibration-students:{seed}:{topic}").sample(range(2**32), students)
            for topic in TOPICS
        }
        conditions = [(scale, name) for scale in learning_scales for name in POLICY_NAMES]
        conditions.append((0.0, NO_LEARNING_POLICY))
        with ExitStack() as stack:
            writers = {}
            for name, fields in (
                ("students", STUDENT_FIELDS), ("episodes", EPISODE_FIELDS),
                ("diagnostics", DIAGNOSTIC_FIELDS),
            ):
                stream = stack.enter_context((output_dir / f"{name}.csv").open("w", encoding="utf-8", newline=""))
                writers[name] = csv.DictWriter(stream, fieldnames=fields)
                writers[name].writeheader()

            for profile_name, metadata in PROFILE_METADATA.items():
                seeds = weak_seeds[metadata["weak_topic"]]
                for student_index, student_seed in enumerate(seeds):
                    sampled = StudentSimulator(profile_name, split=split, dynamics=dynamics, population=population)
                    sampled.reset(student_seed)
                    parameters = sampled.parameters
                    initial = dict(parameters.initial_mastery)
                    rates = dict(parameters.learning_rates)
                    student_id = parameters.student_id
                    writers["students"].writerow({
                        "student_id": student_id, "profile": profile_name, "split": split,
                        "student_index": student_index, "student_seed": student_seed,
                        "initial_mastery": _json(initial), "learning_rates": _json(rates),
                    })
                    student_rows += 1
                    ceiling = score_ceiling(parameters, posttest, dynamics)
                    for budget in budgets:
                        for scale, policy_name in conditions:
                            # Keep the sampled individual fixed; only the intervention changes.
                            student = StudentSimulator(
                                parameters, split=split, dynamics=replace(dynamics, learning_scale=scale),
                                record_diagnostics=True,
                            )
                            env = TutoringEnv(student, bank, pretest, posttest, budget, record_steps=False)
                            observation = env.reset(student_seed)
                            expected_pre = student.expected_score(pretest)
                            action_rng = Random(f"calibration-policy:{student_seed}")
                            if policy_name in ("Fixed curriculum", NO_LEARNING_POLICY):
                                policy = FixedCurriculum(bank.actions)
                            elif policy_name == "Recent accuracy":
                                policy = RecentAccuracy(env.difficulties)
                            else:
                                policy = None
                            for _ in range(budget):
                                action = (action_rng.choice(bank.actions) if policy is None
                                          else policy.choose(observation))
                                observation, _, _ = env.step(action)
                                diagnostic = student.diagnostics[-1].to_dict()
                                diagnostic["correct"] = int(diagnostic["correct"])
                                diagnostic["mastery_before"] = _json(diagnostic["mastery_before"])
                                diagnostic["mastery_after"] = _json(diagnostic["mastery_after"])
                                writers["diagnostics"].writerow({
                                    "learning_scale": scale, "budget": budget, "policy": policy_name,
                                    "profile": profile_name, "split": split, "student_id": student_id,
                                    "student_seed": student_seed, **diagnostic,
                                })
                                diagnostic_rows += 1
                            expected_post = student.expected_score(posttest)
                            gain = env.post_score - env.pre_score
                            writers["episodes"].writerow({
                                "learning_scale": scale, "budget": budget, "policy": policy_name,
                                "profile": profile_name, "split": split, "student_id": student_id,
                                "student_index": student_index, "student_seed": student_seed,
                                "expected_pre_score": expected_pre, "expected_post_score": expected_post,
                                "expected_gain": expected_post - expected_pre,
                                "pre_score": env.pre_score, "post_score": env.post_score, "gain": gain,
                                "mean_learning_rate": mean(rates.values()),
                                "initial_mastery": _json(initial), "final_mastery": _json(student.mastery),
                                "learning_rates": _json(rates),
                            })
                            groups[scale, budget, policy_name, profile_name].append(
                                (expected_pre, expected_post, env.pre_score, env.post_score, ceiling)
                            )
                            episode_rows += 1

        summaries = []
        for (scale, budget, policy_name, profile_name), rows in groups.items():
            expected_pre = [row[0] for row in rows]
            expected_post = [row[1] for row in rows]
            expected_gains = [row[1] - row[0] for row in rows]
            pre_scores = [row[2] for row in rows]
            post_scores = [row[3] for row in rows]
            gains = [row[3] - row[2] for row in rows]
            ceiling = mean(row[4] for row in rows)
            summaries.append({
                "learning_scale": scale, "budget": budget, "policy": policy_name,
                "profile": profile_name, "split": split, "students": len(rows),
                "mean_expected_pre_score": mean(expected_pre),
                "mean_expected_post_score": mean(expected_post),
                "mean_expected_gain": mean(expected_gains), "std_expected_gain": _sample_std(expected_gains),
                "mean_pre_score": mean(pre_scores), "mean_post_score": mean(post_scores),
                "mean_gain": mean(gains), "std_gain": _sample_std(gains),
                "response_model_score_ceiling": ceiling,
                "mean_gap_to_score_ceiling": ceiling - mean(expected_post),
            })
        with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summaries)
        config.update({
            "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "student_rows": student_rows, "episode_rows": episode_rows, "diagnostic_rows": diagnostic_rows,
        })
        save_config()
    except BaseException as error:
        config["status"] = "failed"
        config["error"] = f"{type(error).__name__}: {error}"
        save_config()
        raise

    print("Student simulator calibration: hidden-state diagnostics, not RL or real-student results.")
    print(f"Split: {split} | Individuals per profile: {students} | Learning-scale sensitivity: {learning_scales}")
    print("Values below are mean expected post-test scores across the three weak-skill groups.")
    print(f"{'Scale':>6} {'Budget':>6} {'Pace':<5} {'Fixed':>9} {'Random':>9} {'Recent':>9} {'No learn':>9}")
    for scale in (*learning_scales, 0.0):
        for budget in budgets:
            for pace in ("slow", "fast"):
                values = []
                for name in (*POLICY_NAMES, NO_LEARNING_POLICY):
                    matching = [row[1] for (s, b, policy_name, profile), rows in groups.items()
                                if s == scale and b == budget and policy_name == name
                                and PROFILE_METADATA[profile]["pace"] == pace for row in rows]
                    values.append(f"{mean(matching):>9.1%}" if matching else f"{'-':>9}")
                print(f"{scale:>6g} {budget:>6} {pace:<5} " + " ".join(values))
    print(f"Saved {student_rows} students, {episode_rows} episodes, and {diagnostic_rows} diagnostic steps: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=100, help="Distinct sampled individuals per profile")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(PRACTICE_BUDGETS))
    parser.add_argument("--learning-scales", nargs="+", type=float, default=list(DEFAULT_LEARNING_SCALES))
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, help="New output directory; must not exist")
    args = parser.parse_args()
    try:
        _validate_options(args.students, args.budgets, args.learning_scales, args.split)
        calibrate(args.students, args.seed, args.budgets,
                  args.output_dir if args.output_dir is not None else new_output_directory(),
                  learning_scales=args.learning_scales, split=args.split)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
