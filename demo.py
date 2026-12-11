"""Run one pretest -> 18-question practice -> post-test integration demonstration.

The question bank provides mathematical questions and exact reference answers.
StudentSimulator samples correctness from its learning model; it does not submit
a numeric answer. This demonstration checks integration, not RL effectiveness.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from uuid import uuid4

from config import DIFFICULTIES, FIRST_SEED, PRACTICE_BUDGET, TOPICS
from experiment import ExperimentLog, log_diagnostic, log_student
from mocks import PROFILE_METADATA, PROFILES
from policies import FixedCurriculum, RecentAccuracy
from question_bank import FractionQuestionBank
from student import DynamicsConfig, PopulationConfig, StudentSimulator
from tutoring import TutoringEnv
from tutor_policy import CHECKPOINT, DEFAULT_POLICY, default_tutor


ASSESSMENT_ITEMS_PER_ACTION = 2
POLICY_NAMES = {"mastery": DEFAULT_POLICY, "fixed": "Fixed curriculum", "recent": "Recent accuracy"}


def new_output_directory() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(__file__).resolve().parent / "results" / f"demo-{timestamp}-{uuid4().hex[:8]}"


def run_demo(seed: int, profile_name: str, policy_choice: str, output_dir: Path, split="validation") -> Path:
    """Save all mathematical items and observable events for one student."""
    output_dir = Path(output_dir).resolve()
    bank = FractionQuestionBank(seed=seed)
    # Reserve both assessments before practice so their expressions stay held out.
    pretest = bank.assessment("demo-pretest", ASSESSMENT_ITEMS_PER_ACTION)
    posttest = bank.assessment("demo-posttest", ASSESSMENT_ITEMS_PER_ACTION)
    dynamics = DynamicsConfig()
    population = PopulationConfig()
    student = StudentSimulator(profile_name, split=split, dynamics=dynamics,
                               population=population, record_diagnostics=True)
    env = TutoringEnv(student, bank, pretest, posttest, PRACTICE_BUDGET)
    policy_name = POLICY_NAMES[policy_choice]
    if policy_choice == "mastery":
        policy = default_tutor(PRACTICE_BUDGET)
    elif policy_choice == "fixed":
        policy = FixedCurriculum(bank.actions)
    else:
        policy = RecentAccuracy(env.difficulties)
    source_dir = Path(__file__).resolve().parent
    configuration = {
        "schema_version": 3,
        "purpose": "Single-student integration demo; not a trained-RL result.",
        "question_bank": "FractionQuestionBank",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "topics": TOPICS,
        "difficulties": DIFFICULTIES,
        "profile": profile_name,
        "profile_metadata": PROFILE_METADATA[profile_name],
        "student_simulator": "StudentSimulator",
        "student_population": population.to_dict(), "student_dynamics": dynamics.to_dict(),
        "split": split, "privileged_logs": ["students.csv", "diagnostics.csv"],
        "seed": seed,
        "practice_budget": PRACTICE_BUDGET,
        "policy": policy_name,
        "training_episodes": 0,
        "assessment_items_per_action": ASSESSMENT_ITEMS_PER_ACTION,
        "assessment_item_counts": {"demo-pretest": len(pretest), "demo-posttest": len(posttest)},
        "score_units": "fraction in [0, 1]; gain is post_score minus pre_score",
        "student_response": "Simulated correctness only; no numeric student answer is generated.",
        "python_version": sys.version,
        "source_sha256": {
            name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
            for name in (
                "config.py", "demo.py", "experiment.py", "mocks.py", "policies.py",
                "question_bank.py", "student.py", "tutoring.py",
                "tutor_policy.py", "substitution.py", CHECKPOINT,
            )
        },
    }
    identity = {
        "episode_id": "demo:0", "training_seed": "", "student_seed": seed,
        "student_index": 0, "profile": profile_name, "policy": policy_name,
        "practice_budget": PRACTICE_BUDGET,
    }

    with ExperimentLog(output_dir, configuration) as log:
        for form_name, questions in (("demo-pretest", pretest), ("demo-posttest", posttest)):
            for question in questions:
                log.write("assessments", {
                    "form": form_name, "question_id": question.id, "topic": question.topic,
                    "difficulty": question.difficulty, "question_text": question.text,
                    "reference_answer": question.reference_answer,
                })

        observation = env.reset(seed)
        parameters = student.parameters.to_dict()
        identity.update({"student_id": parameters["student_id"], "split": parameters["split"]})
        log_student(log, student, seed, set())
        log.configuration["student_parameters"] = parameters
        log.save_configuration()
        print("Integration demo: pretest -> practice -> post-test")
        print("Student correctness is simulated; displayed reference answers are exact.")
        print(f"Profile: {profile_name} | Policy: {policy_name} | Seed: {seed}")
        print(f"Pretest: {env.pre_score:.1%} ({len(pretest)} assessment questions)")
        print("\nPractice questions:")
        episode_return = 0.0
        done = False
        if policy_choice == "mastery":
            print("The topic selector uses practice history. Difficulty maximizes predicted improvement")
            print("on future questions in that topic, equally weighting slow and fast learning.")
        for step in range(PRACTICE_BUDGET):
            action = policy.choose(observation)
            if policy_choice == "mastery":
                evidence = ("no practice answers yet" if step == 0 else
                            f"updated from the previous {'correct' if observation.previous_correct else 'incorrect'} answer")
                estimates = ", ".join(f"{level} {100*gain:+.3f} pp"
                                      for level, gain in zip(DIFFICULTIES, policy.gains))
                print(f"  Decision {step+1} ({evidence}) | {action[0]} | {estimates} | choose {action[1]}")
            observation, reward, done = env.step(action)
            episode_return += reward
            record = env.history[-1]
            row = asdict(record)
            row["correct"] = int(row["correct"])
            row["done"] = int(row["done"])
            log.write("steps", {**identity, **row})
            log_diagnostic(log, student, identity)
            correctness = "correct" if record.correct else "incorrect"
            print(f"{record.step:>2}. [{record.topic}/{record.difficulty}] "
                  f"{record.question_text} Reference: {record.reference_answer}; "
                  f"simulated response: {correctness}")

        if not done or len(env.history) != PRACTICE_BUDGET:
            raise RuntimeError("Episode did not complete the configured practice budget.")
        gain = env.post_score - env.pre_score
        log.write("episodes", {
            **identity, "pre_score": env.pre_score, "post_score": env.post_score,
            "gain": gain, "episode_return": episode_return,
        })
        log.write("summary", {
            "policy": policy_name, "profile": profile_name, "practice_budget": PRACTICE_BUDGET,
            "episodes": 1, "training_runs": 0, "mean_pre_score": env.pre_score,
            "mean_post_score": env.post_score, "mean_gain": gain,
            "std_gain_by_training_seed": "", "reference_policy": policy_name,
            "paired_gain_vs_reference": 0.0,
        })
        print(f"\nPost-test: {env.post_score:.1%} ({len(posttest)} assessment questions)")
        print(f"Gain: {100 * gain:+.2f} percentage points")
        print(f"Saved demo logs: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--profile", choices=tuple(PROFILES), default=next(iter(PROFILES)))
    parser.add_argument("--policy", choices=tuple(POLICY_NAMES), default="mastery")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, help="New result directory; must not already exist")
    args = parser.parse_args()
    try:
        run_demo(args.seed, args.profile, args.policy, args.output_dir or new_output_directory(), args.split)
    except FileExistsError:
        parser.error("Output directory already exists; choose a new directory to preserve earlier runs.")


if __name__ == "__main__":
    main()
