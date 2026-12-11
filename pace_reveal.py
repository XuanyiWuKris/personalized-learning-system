"""Compare oracle pace disclosure before practice, after six answers, and never."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import cycle, islice
from pathlib import Path
from random import Random
from statistics import mean, stdev

from config import PRACTICE_BUDGETS
from policies import FixedCurriculum
from question_bank import FractionQuestionBank
from student import StudentSimulator
from substitution import (SubstitutionPolicy, features, fit_regression, matched_students,
                          replay, rollout_samples, tune)
from tutoring import TutoringEnv


def run(budget, path):
    bank = FractionQuestionBank(42)
    forms = {k: bank.assessment(f"substitution-{k}", 1 if k == "training" else 12)
             for k in ("pre", "training", "validation", "test")}
    schedule = tuple(islice(cycle(FixedCurriculum(bank.actions).sequence), budget))
    items = dict(zip(bank.actions, forms["training"]))
    rng = Random("matched-cohort:42")
    validation = [rng.randrange(2**32) for _ in range(24)]
    test = [rng.randrange(2**32) for _ in range(100)]
    path.mkdir(parents=True, exist_ok=False)
    config = dict(budget=budget, training_episodes_per_seed=600, training_seeds=list(range(42,47)),
                  validation_sextets=24, test_sextets=100, thresholds={})
    with (path / "episodes.csv").open("w", newline="") as episodes, (path / "inference.csv").open("w", newline="") as inference:
        rows = csv.writer(episodes)
        rows.writerow(["training_seed", "student_seed", "weak_skill", "pace", "reveal", "gain",
                       "sampled_gain", "pace_swap_loss", "actions"])
        diagnostic = csv.writer(inference)
        diagnostic.writerow(["training_seed", "completed_questions", "correct", "students"])
        for seed in config["training_seeds"]:
            # All three arms use exactly the same training prefixes and substitution labels.
            samples, labels, paces = rollout_samples(bank, forms, schedule, 600, seed)
            signs = [1 if pace == "fast" else -1 for pace in paces]
            blind, informed = [], {"slow": [], "fast": []}
            detectors = []
            for x, y in zip(samples, labels):
                blind.append(fit_regression(x, y))
                # Shared action coefficients plus a pace interaction for each public feature.
                augmented = [f + [sign*v for v in f] for f, sign in zip(x, signs)]
                joint = fit_regression(augmented, y)
                width = len(x[0])
                for pace, sign in (("slow", -1), ("fast", 1)):
                    informed[pace].append([[w[i] + sign*w[width+i] for i in range(width)] for w in joint])
                # A separate readout estimates pace from public history for diagnosis only.
                detectors.append(fit_regression(x, [(v,) for v in signs])[0])

            blind_policy = SubstitutionPolicy(bank.actions, schedule, blind, True)
            tune(blind_policy, bank, forms, validation)
            config["thresholds"][seed] = blind_policy.threshold
            informed_policies = {p: SubstitutionPolicy(bank.actions, schedule, w, True) for p,w in informed.items()}
            for policy in informed_policies.values():
                policy.threshold = blind_policy.threshold  # Hold switching rule fixed across arms.
            correct = Counter()
            for student_seed in test:
                students = matched_students(student_seed, "test")
                blind_paths = {}
                for condition, reveal_step in (("never", budget), ("after_6", 6), ("start", 0)):
                    runs = {}
                    for (weak, pace), params in students.items():
                        env = TutoringEnv(StudentSimulator(params), bank, forms["pre"], forms["test"], budget)
                        obs = env.reset(student_seed)
                        pre = env.student.expected_score(forms["pre"])
                        actions = []
                        for step in range(budget):
                            # The switch is evaluated before choosing the next question.
                            policy = blind_policy if step < reveal_step else informed_policies[pace]
                            if condition == "never":
                                prediction = sum(w*v for w,v in zip(detectors[step], features(obs))) >= 0
                                correct[step] += prediction == (pace == "fast")
                            action = policy.choose(obs)
                            actions.append(action)
                            obs, _, _ = env.step(action)
                        if condition == "never":
                            blind_paths[weak, pace] = actions
                        elif condition == "after_6":
                            assert actions[:6] == blind_paths[weak, pace][:6]
                        runs[weak, pace] = actions, env.student.expected_score(forms["test"])-pre, env.post_score-env.pre_score
                    # Recompute the original pace-swap diagnostic under each disclosure regime.
                    for (weak, pace), (actions, gain, sampled) in runs.items():
                        donor = runs[weak, "fast" if pace == "slow" else "slow"][0]
                        swapped = replay(students[weak, pace], student_seed, donor, items, forms["test"])
                        rows.writerow([seed, student_seed, weak, pace, condition, gain, sampled, gain-swapped,
                                       " ".join(str(bank.actions.index(a)) for a in actions)])
            for step in range(budget):
                diagnostic.writerow([seed, step, correct[step], len(test)*6])
            print(f"Budget {budget}, completed seed {seed}", flush=True)
    (path / "config.json").write_text(json.dumps(config, indent=2))



def summarize(path):
    # Pair the three interventions within student and seed, then cluster by matched sextet.
    groups = defaultdict(dict)
    with (path / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            key = (row["student_seed"], row["training_seed"], row["weak_skill"], row["pace"])
            groups[key][row["reveal"]] = row
    with (path / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["outcome", "comparison", "mean_pp", "paired_cohort_se_pp"])
        for metric in ("gain", "pace_swap_loss"):
            values = defaultdict(lambda: defaultdict(list))
            for (student_seed, _, _, _), rows in groups.items():
                arm = {name: 100*float(row[metric]) for name,row in rows.items()}
                for name in ("never", "after_6", "start"):
                    values[name][student_seed].append(arm[name])
                for a,b in (("after_6", "never"), ("start", "never"), ("start", "after_6")):
                    values[f"{a}-minus-{b}"][student_seed].append(arm[a]-arm[b])
            for name, blocks in values.items():
                means = [mean(block) for block in blocks.values()]
                writer.writerow([metric, name, mean(means), stdev(means)/len(means)**0.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget", required=True, type=int, choices=PRACTICE_BUDGETS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.practice_budget, args.output_dir)
    summarize(args.output_dir)
