"""Train and compare tutoring policies on matched synthetic student episodes."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys
from uuid import uuid4

from config import (
    DIFFICULTIES, EVALUATION_STUDENTS, FIRST_SEED, PRACTICE_BUDGET,
    TOPICS, TRAINING_EPISODES, TRAINING_RUNS,
)
from mocks import PROFILE_METADATA, PROFILES
from policies import FixedCurriculum, QLearning, RecentAccuracy
from question_bank import FractionQuestionBank
from student import DynamicsConfig, PopulationConfig, StudentSimulator
from tutoring import TutoringEnv
from tutor_policy import CHECKPOINT, DEFAULT_POLICY, default_tutor


IDENTITY_FIELDS = (
    "episode_id", "training_seed", "student_seed", "student_index", "student_id", "split", "profile", "policy",
    "practice_budget",
)
RESULT_FIELDS = {
    "steps": (
        *IDENTITY_FIELDS, "step", "question_id", "topic", "difficulty", "correct", "reward", "done",
        "question_text", "reference_answer",
    ),
    "assessments": ("form", "question_id", "topic", "difficulty", "question_text", "reference_answer"),
    "students": ("student_id", "split", "profile", "student_seed", "initial_mastery", "learning_rates"),
    "diagnostics": (
        *IDENTITY_FIELDS, "step", "question_id", "topic", "difficulty", "probability_correct",
        "correct", "mastery_before", "mastery_after", "learning_gain",
    ),
    "episodes": (*IDENTITY_FIELDS, "pre_score", "post_score", "gain", "episode_return"),
    "summary": (
        "policy", "profile", "practice_budget", "episodes", "training_runs", "mean_pre_score",
        "mean_post_score", "mean_gain", "std_gain_by_training_seed", "reference_policy",
        "paired_gain_vs_reference",
    ),
}


class ExperimentLog:
    """Stream raw evaluation records into a fresh, self-describing run directory."""

    def __init__(self, output_dir: Path, configuration: dict):
        # Never overwrite an earlier experiment, including partially completed runs.
        output_dir.mkdir(parents=True, exist_ok=False)
        self.directory = output_dir
        self.configuration = {**configuration, "status": "running"}
        self.stack = ExitStack()
        self.writers = {}

    def __enter__(self):
        try:
            self.save_configuration()
            for name, fields in RESULT_FIELDS.items():
                stream = self.stack.enter_context(
                    (self.directory / f"{name}.csv").open("w", newline="", encoding="utf-8")
                )
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                self.writers[name] = writer
        except BaseException:
            self.stack.close()
            raise
        return self

    def save_configuration(self):
        (self.directory / "config.json").write_text(
            json.dumps(self.configuration, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )

    def write(self, name: str, row: dict):
        self.writers[name].writerow(row)

    def __exit__(self, error_type, error, traceback):
        self.stack.close()
        self.configuration["status"] = "complete" if error_type is None else "failed"
        self.configuration["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if error_type is not None:
            self.configuration["error"] = f"{error_type.__name__}: {error}"
        self.save_configuration()
        return False


def log_student(log, student, seed, recorded_ids):
    """Save hidden individual parameters once, outside the policy observation."""
    if log is None:
        return
    parameters = student.parameters.to_dict()
    student_id = parameters["student_id"]
    if student_id in recorded_ids:
        return
    recorded_ids.add(student_id)
    log.write("students", {
        "student_id": student_id, "split": parameters["split"],
        "profile": parameters["profile_name"], "student_seed": seed,
        "initial_mastery": json.dumps(parameters["initial_mastery"], sort_keys=True),
        "learning_rates": json.dumps(parameters["learning_rates"], sort_keys=True),
    })


def log_diagnostic(log, student, identity):
    """Export privileged simulator state to a separate analysis-only table."""
    if log is None:
        return
    record = student.diagnostics[-1].to_dict()
    for name in ("mastery_before", "mastery_after"):
        record[name] = json.dumps(record[name], sort_keys=True)
    record["correct"] = int(record["correct"])
    log.write("diagnostics", {**identity, **record})


def train(policy, environments, episodes, seed, *, log=None, recorded_ids=None):
    """Learn across profiles without giving the policy their identities."""
    rng = Random(seed)
    if recorded_ids is None:
        recorded_ids = set()
    for episode in range(episodes):
        env = rng.choice(environments)
        student_seed = rng.randrange(2**32)
        observation = env.reset(student_seed, measure_pretest=False)
        log_student(log, env.student, student_seed, recorded_ids)
        epsilon = 1.0 - 0.95 * episode / max(1, episodes - 1)
        for _ in range(env.practice_budget):
            action = policy.choose(observation, epsilon)
            next_observation, reward, done = env.step(action)
            policy.update(observation, action, reward, next_observation, done)
            observation = next_observation


def compare(
    practice_budget, episodes, evaluation_students, seed, runs, shape_reward,
    compare_probes=False, probe_interval=3, probe_scale=0.10, *, log=None,
    evaluation_split="test", student_dynamics=None, student_population=None,
):
    """Report paired learning gains and allocation of practice by student profile."""
    bank = FractionQuestionBank(seed=seed)
    student_dynamics = student_dynamics or DynamicsConfig()
    student_population = student_population or PopulationConfig()
    # Build all reserved forms before practice starts. Contents and IDs are disjoint.
    pretest = bank.assessment("pretest", items_per_action=12)
    training_posttest = bank.assessment("training-posttest", items_per_action=12)
    evaluation_posttest = bank.assessment("evaluation-posttest", items_per_action=12)
    probes = bank.assessment("training-probe", items_per_action=1)
    if log is not None:
        for form, questions in (
            ("pretest", pretest), ("training-posttest", training_posttest),
            ("evaluation-posttest", evaluation_posttest), ("training-probe", probes),
        ):
            for question in questions:
                log.write("assessments", {
                    "form": form, "question_id": question.id, "topic": question.topic,
                    "difficulty": question.difficulty, "question_text": question.text,
                    "reference_answer": question.reference_answer,
                })
    training_modes = {"Q-learning": "streak" if shape_reward else "terminal"}
    if compare_probes:
        training_modes.update({
            "Q-learning streak": "streak",
            "Probe per question": "question",
            "Probe per block": "block",
        })
    training_envs = {}
    for name, mode in training_modes.items():
        training_envs[name] = []
        for profile_name in PROFILES:
            student = StudentSimulator(
                profile_name, split="train", dynamics=student_dynamics, population=student_population,
            )
            probe_score = partial(student.expected_score, probes) if mode in ("question", "block") else None
            training_envs[name].append(TutoringEnv(
                student, bank, pretest, training_posttest, practice_budget,
                shape_reward=mode == "streak", probe_score=probe_score, probe_block=mode == "block",
                probe_interval=probe_interval, probe_scale=probe_scale,
                record_steps=False,
            ))
    evaluation_envs = {
        name: TutoringEnv(StudentSimulator(
            name, split=evaluation_split, dynamics=student_dynamics, population=student_population,
            record_diagnostics=log is not None,
        ), bank, pretest, evaluation_posttest, practice_budget)
        for name in PROFILES
    }

    fixed = FixedCurriculum(bank.actions)
    adaptive = RecentAccuracy(next(iter(evaluation_envs.values())).difficulties)
    mastery = default_tutor(practice_budget)
    policy_names = (DEFAULT_POLICY, *training_modes, "Fixed curriculum", "Recent accuracy")
    scores = {(policy, profile): [] for policy in policy_names for profile in PROFILES}
    seed_gains = {key: {} for key in scores}
    action_counts = {key: Counter() for key in scores}
    paired_gaps = {name: [] for name in policy_names[1:]}
    evaluation_rng = Random(f"evaluation:{seed}")
    # Evaluate every trained model on the same held-out individuals. This keeps
    # variation across training seeds conditional on one fixed evaluation cohort.
    evaluation_student_seeds = {
        topic: [evaluation_rng.randrange(2**32) for _ in range(evaluation_students)]
        for topic in TOPICS
    }
    recorded_ids = set()

    for run in range(runs):
        training_seed = seed + run
        learners = []
        for name, mode in training_modes.items():
            learner = QLearning(bank.actions, training_seed, mode == "streak")
            train(learner, training_envs[name], episodes, training_seed, log=log, recorded_ids=recorded_ids)
            learners.append(learner)
        run_gaps = {name: [] for name in paired_gaps}
        for profile_index, (profile, env) in enumerate(evaluation_envs.items()):
            for student_index in range(evaluation_students):
                # Match the starting profile and random draws across all policies.
                # Slow/fast versions additionally share their starting knowledge.
                student_seed = evaluation_student_seeds[PROFILE_METADATA[profile]["weak_topic"]][student_index]
                gains = []
                for name, policy in zip(policy_names, (mastery, *learners, fixed, adaptive)):
                    observation = env.reset(student_seed)
                    parameters = env.student.parameters.to_dict()
                    log_student(log, env.student, student_seed, recorded_ids)
                    identity = {
                        "episode_id": f"{training_seed}:{profile_index}:{student_index}",
                        "training_seed": training_seed, "student_seed": student_seed,
                        "student_index": student_index, "profile": profile, "policy": name,
                        "student_id": parameters["student_id"], "split": parameters["split"],
                        "practice_budget": practice_budget,
                    }
                    episode_return = 0.0
                    for _ in range(practice_budget):
                        action = policy.choose(observation)
                        action_counts[name, profile][action] += 1
                        observation, reward, _ = env.step(action)
                        episode_return += reward
                        if log is not None:
                            record = asdict(env.history[-1])
                            record["correct"] = int(record["correct"])
                            record["done"] = int(record["done"])
                            log.write("steps", {**identity, **record})
                            log_diagnostic(log, env.student, identity)
                    scores[name, profile].append((env.pre_score, env.post_score))
                    gain = env.post_score - env.pre_score
                    gains.append(gain)
                    seed_gains[name, profile].setdefault(training_seed, []).append(gain)
                    if log is not None:
                        log.write("episodes", {
                            **identity, "pre_score": env.pre_score, "post_score": env.post_score,
                            "gain": gain, "episode_return": episode_return,
                        })
                for name, gain in zip(run_gaps, gains[1:]):
                    run_gaps[name].append(gain - gains[0])
        for name, gaps in run_gaps.items():
            paired_gaps[name].append(mean(gaps))

    # Report paired gains separately from the action distributions.
    print(f"Budget: {practice_budget} | Training episodes per seed: {episodes:,} | "
          f"Training seeds: {seed} through {seed + runs - 1}")
    print(f"Evaluation students per profile per seed: {evaluation_students}")
    if compare_probes:
        print(f"Training probes every {probe_interval} questions | Probe scale: {probe_scale:g}")
    else:
        print(f"Training reward shaping: {'on' if shape_reward else 'off'}")
    width = 21 if compare_probes else 18
    profile_width = max(18, max(map(len, PROFILES)))
    print(f"\n{'Policy':<{width}} {'Profile':<{profile_width}} {'Pretest':>8} {'Post-test':>10} {'Gain (pp)':>10}")
    for (name, profile), results in scores.items():
        pretest_mean, posttest_mean = map(mean, zip(*results))
        print(f"{name:<{width}} {profile:<{profile_width}} {pretest_mean:>8.1%} {posttest_mean:>10.1%} "
              f"{100 * (posttest_mean - pretest_mean):>+10.2f}")
        if log is not None:
            per_seed = [mean(gains) for gains in seed_gains[name, profile].values()]
            reference_gain = mean(post - pre for pre, post in scores[policy_names[0], profile])
            log.write("summary", {
                "policy": name, "profile": profile, "practice_budget": practice_budget,
                "episodes": len(results), "training_runs": runs, "mean_pre_score": pretest_mean,
                "mean_post_score": posttest_mean, "mean_gain": posttest_mean - pretest_mean,
                "std_gain_by_training_seed": stdev(per_seed) if len(per_seed) > 1 else "",
                "reference_policy": policy_names[0],
                "paired_gain_vs_reference": posttest_mean - pretest_mean - reference_gain,
            })

    if compare_probes:
        print(f"\nMean held-out gains and paired differences vs {DEFAULT_POLICY} (pp)")
        print(f"{'Policy':<{width}} {'Mean gain':>10} {'Difference':>11}  Difference by training seed")
        for name in policy_names:
            gain = mean(post - pre for profile in PROFILES for pre, post in scores[name, profile])
            gaps = paired_gaps.get(name, [0.0] * runs)
            by_seed = ", ".join(f"{100 * gap:+.2f}" for gap in gaps)
            print(f"{name:<{width}} {100 * gain:>+10.2f} {100 * mean(gaps):>+11.2f}  {by_seed}")
    else:
        print(f"\n{DEFAULT_POLICY} gain minus comparison gain (percentage points, paired)")
        for name, gaps in paired_gaps.items():
            by_seed = ", ".join(f"{-100 * gap:+.2f}" for gap in gaps)
            print(f"  vs {name}: {-100 * mean(gaps):+.2f} overall [{by_seed} by training seed]")

    action_labels = [f"{topic}/{level}" for topic, level in bank.actions]
    action_widths = [max(15, len(label)) for label in action_labels]
    print("\nPractice share by action")
    print(f"{'Policy':<{width}} {'Profile':<{profile_width}} " + " ".join(
        f"{label:>{size}}" for label, size in zip(action_labels, action_widths)
    ))
    for (name, profile), counts in action_counts.items():
        shares = [counts[action] / counts.total() for action in bank.actions]
        print(f"{name:<{width}} {profile:<{profile_width}} " + " ".join(
            f"{share:>{size}.1%}" for share, size in zip(shares, action_widths)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget", type=int, default=PRACTICE_BUDGET)
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES, help="Training episodes per seed")
    parser.add_argument("--evaluation-students", type=int, default=EVALUATION_STUDENTS, help="Per profile per seed")
    parser.add_argument("--seed", type=int, default=FIRST_SEED, help="First training seed")
    parser.add_argument("--runs", type=int, default=TRAINING_RUNS, help="Number of training seeds")
    parser.add_argument("--output-dir", type=Path, help="New result directory; existing directories are never overwritten")
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="test",
                        help="Use validation while selecting settings; reserve test for final reporting")
    parser.add_argument("--learning-scale", type=float, default=1.0, help="Simulator learning-rate multiplier")
    reward_mode = parser.add_mutually_exclusive_group()
    reward_mode.add_argument("--shape-reward", action="store_true")
    reward_mode.add_argument("--compare-probe-rewards", action="store_true")
    parser.add_argument("--probe-interval", type=int, default=3, help="Questions between training probes")
    parser.add_argument("--probe-scale", type=float, default=0.10, help="Multiplier on expected score gains")
    args = parser.parse_args()
    if min(args.practice_budget, args.episodes, args.evaluation_students, args.runs) < 1:
        parser.error("Budget, episode count, evaluation student count, and run count must be positive.")
    if args.probe_interval < 1 or not 0 <= args.probe_scale <= 1:
        parser.error("Probe interval must be positive and probe scale must be in [0, 1].")
    try:
        student_dynamics = DynamicsConfig(learning_scale=args.learning_scale)
        student_population = PopulationConfig()
    except ValueError as error:
        parser.error(str(error))
    created_at = datetime.now(timezone.utc)
    output_dir = args.output_dir or Path("results") / (
        f"run-{created_at:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    )
    source_dir = Path(__file__).resolve().parent
    configuration = {
        "schema_version": 3, "default_policy": DEFAULT_POLICY,
        **{name: value for name, value in vars(args).items() if name != "output_dir"},
        "output_dir": str(output_dir.resolve()), "created_at_utc": created_at.isoformat(),
        "topics": TOPICS, "difficulties": DIFFICULTIES, "profiles": PROFILES,
        "profile_metadata": PROFILE_METADATA,
        "student_simulator": "StudentSimulator",
        "student_population": student_population.to_dict(),
        "student_dynamics": student_dynamics.to_dict(),
        "student_splits": {"training": "train", "evaluation": args.evaluation_split},
        "evaluation_pairing": "Same held-out individuals across policies, budgets, and training seeds; paired slow/fast starting knowledge",
        "privileged_logs": ["students.csv", "diagnostics.csv"],
        "student_response": "Sampled correctness; no numeric student answer is generated",
        "training_seeds": list(range(args.seed, args.seed + args.runs)),
        "assessment_items_per_action": 12,
        "question_bank": "FractionQuestionBank",
        "question_bank_seed": args.seed,
        "question_difficulty": "Rule-based template levels; not calibrated against human responses",
        "learning_rate": 0.10, "discount": 1.0, "epsilon_start": 1.0, "epsilon_end": 0.05,
        "python_version": sys.version,
        "score_units": "fraction in [0, 1]; gain is post_score minus pre_score",
        "evaluation_reward": "terminal post-test score for every policy; training shaping is disabled",
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in ("config.py", "mocks.py", "student.py", "policies.py", "tutoring.py", "question_bank.py", "experiment.py",
                         "substitution.py", "tutor_policy.py", CHECKPOINT)
        },
    }
    try:
        with ExperimentLog(output_dir, configuration) as log:
            print(f"Results: {output_dir.resolve()}", flush=True)
            compare(args.practice_budget, args.episodes, args.evaluation_students, args.seed,
                    args.runs, args.shape_reward, args.compare_probe_rewards, args.probe_interval,
                    args.probe_scale, log=log, evaluation_split=args.evaluation_split,
                    student_dynamics=student_dynamics, student_population=student_population)
    except FileExistsError:
        parser.error(f"Output directory already exists: {output_dir}. Choose a new directory.")


if __name__ == "__main__":
    main()
