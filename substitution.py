"""Train one-question curriculum substitutions and replay matched fraction schedules."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from itertools import cycle, islice
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from config import PRACTICE_BUDGET, PRACTICE_BUDGETS, TOPICS
from mocks import PROFILE_METADATA
from policies import FixedCurriculum
from question_bank import FractionQuestionBank
from student import StudentParameters, StudentSimulator, sample_parameters
from tutoring import TutoringEnv

THRESHOLDS = (0.0, 0.001, 0.003, 0.01, 1.0)  # Final candidate always keeps the curriculum.
PROFILES = {(v["weak_topic"], v["pace"]): k for k, v in PROFILE_METADATA.items()}


def features(obs):
    # Only public observations. The environment retains the last three answers per skill.
    row = [1.0]
    for answers, difficulty in zip(obs.recent_answers, obs.last_difficulties):
        row.extend((len(answers) / 3, sum(answers) / 3,
                    (difficulty + 1) / 3 if answers else 0.0,
                    float(answers[-1]) if answers else 0.0))
    return row


class SubstitutionPolicy:
    def __init__(self, actions, schedule, weights, use_history):
        self.actions = actions
        self.schedule = schedule
        self.weights = weights
        self.use_history = use_history
        self.threshold = 0.0

    def choose(self, observation):
        step = observation.step
        scheduled = self.schedule[step]
        inputs = features(observation) if self.use_history else [1.0]
        scores = [sum(x * w for x, w in zip(inputs, coefficients))
                  for coefficients in self.weights[step]]
        best = max(range(len(scores)), key=scores.__getitem__)
        return self.actions[best] if scores[best] > self.threshold else scheduled


def fit_regression(inputs, targets):
    # Solve the small ridge normal equations for all nine actions together.
    columns = list(zip(*inputs))
    system = []
    for i, col in enumerate(columns):
        gram = [sum(x*y for x, y in zip(col, other)) for other in columns]
        gram[i] += float(i != 0)  # Unit ridge penalty, with an unpenalized intercept.
        system.append(gram + [sum(x*y for x, y in zip(col, target)) for target in zip(*targets)])
    for i in range(len(columns)):
        pivot = system[i][i]  # Positive definite from the ridge and nonempty intercept.
        system[i] = [v / pivot for v in system[i]]
        for j, row in enumerate(system):
            if i != j:
                factor = row[i]
                system[j] = [a - factor*b for a, b in zip(row, system[i])]
    return list(zip(*(row[len(columns):] for row in system)))


def rollout_targets(student, shadow, items, suffix, scheduled):
    # The shadow has the same individual parameters and a private answer stream.
    # Mastery transitions in this simulator depend only on actions and mastery.
    scores = []
    for item in items:
        shadow.mastery = dict(student.mastery)
        shadow.answer(item)
        for later in suffix:
            shadow.answer(later)
        scores.append(shadow.expected_score(items))
    return [score - scores[scheduled] for score in scores]


def rollout_samples(bank, forms, schedule, episodes, seed):
    rng = Random(seed)
    actions = bank.actions
    # One balanced training item per action exactly integrates this simulator's form.
    items = forms["training"]
    assert tuple((q.topic, q.difficulty) for q in items) == actions
    scheduled_items = [items[actions.index(action)] for action in schedule]
    samples = [[] for _ in schedule]
    labels = [[] for _ in schedule]
    paces = []
    for _ in range(episodes):
        student = StudentSimulator(rng.choice(tuple(PROFILE_METADATA)), split="train")
        paces.append(PROFILE_METADATA[student.source]["pace"])
        env = TutoringEnv(student, bank, forms["pre"], items, len(schedule), record_steps=False)
        obs = env.reset(rng.randrange(2**32), measure_pretest=False)
        shadow = StudentSimulator(student.parameters)
        shadow.reset(0)
        for t, scheduled in enumerate(schedule):
            samples[t].append(features(obs))
            labels[t].append(rollout_targets(student, shadow, items, scheduled_items[t+1:],
                                             actions.index(scheduled)))
            # Mix scheduled and random prefixes so training covers some off-schedule histories.
            action = scheduled if rng.random() < 0.5 else rng.choice(actions)
            obs, _, _ = env.step(action)

    return samples, labels, paces


def train(bank, forms, schedule, episodes, seed):
    samples, labels, _ = rollout_samples(bank, forms, schedule, episodes, seed)
    actions = bank.actions
    # Both regressions use precisely the same prefixes and counterfactual labels.
    adaptive = [fit_regression(x, y) for x, y in zip(samples, labels)]
    step_only = [[(mean(col),) for col in zip(*y)] for y in labels]
    return {"history": SubstitutionPolicy(actions, schedule, adaptive, True),
            "step_only": SubstitutionPolicy(actions, schedule, step_only, False)}


def matched_students(seed, split):
    # Rotate the very same mastery vector. Only weak-skill identity or pace changes.
    anchor = sample_parameters(PROFILES[TOPICS[0], "slow"], seed, split)
    result = {}
    for (weak, pace), name in PROFILES.items():
        native = sample_parameters(name, seed, split)
        offset = TOPICS.index(weak)
        mastery = {topic: anchor.initial_mastery[TOPICS[(i-offset) % len(TOPICS)]]
                   for i, topic in enumerate(TOPICS)}
        result[weak, pace] = StudentParameters(mastery, native.learning_rates, name,
                                               f"matched:{native.student_id}", split)
    return result


def trajectory(bank, forms, params, seed, policy, budget=PRACTICE_BUDGET):
    env = TutoringEnv(StudentSimulator(params), bank, forms["pre"], forms[params.split], budget)
    obs = env.reset(seed)
    before = env.student.expected_score(forms["pre"])
    for _ in range(budget):
        obs, _, _ = env.step(policy.choose(obs))
    actions = tuple((r.topic, r.difficulty) for r in env.history)
    return actions, env.student.expected_score(forms[params.split]) - before, env.post_score - env.pre_score


def replay(params, seed, sequence, items, posttest):
    # The recipient gets the donor's ordered actions. Item text is inert within an action.
    student = StudentSimulator(params)
    student.reset(seed)
    before = student.expected_score(posttest)
    for action in sequence:
        student.answer(items[action])
    return student.expected_score(posttest) - before


def tune(policy, bank, forms, seeds):
    scores = {}
    for threshold in THRESHOLDS:
        policy.threshold = threshold
        scores[threshold] = mean(trajectory(bank, forms, params, seed, policy, len(policy.schedule))[1]
                                 for seed in seeds for params in matched_students(seed, "validation").values())
    policy.threshold = max(scores, key=lambda t: (scores[t], t))
    return scores


def evaluate(bank, forms, policy, seeds, training_seed, name, writer, budget):
    items = dict(zip(bank.actions, forms["training"]))
    for seed in seeds:
        students = matched_students(seed, "test")
        runs = {key: trajectory(bank, forms, p, seed, policy, budget) for key, p in students.items()}
        for (weak, pace), (sequence, own, sampled) in runs.items():
            params = students[weak, pace]
            def donor_gain(key):
                return replay(params, seed, runs[key][0], items, forms["test"])
            assert abs(donor_gain((weak, pace)) - own) < 1e-12
            other_pace = "fast" if pace == "slow" else "slow"
            pace_gain = donor_gain((weak, other_pace))
            skill_gains = [donor_gain((topic, pace)) for topic in TOPICS if topic != weak]
            writer.writerow([training_seed, seed, name, weak, pace, own, sampled, pace_gain,
                             *skill_gains, own - pace_gain, own - mean(skill_gains),
                             " ".join(str(bank.actions.index(a)) for a in sequence)])


def summarize(path):
    # Average within matched sextet and across training seeds before computing cohort SE.
    metrics = ("own_gain", "sampled_gain", "pace_loss", "weak_skill_loss")
    cells = defaultdict(list)
    with (path / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            for metric in metrics:
                cells[row["policy"], metric, row["student_seed"]].append(float(row[metric]))
    seeds = sorted({seed for _, _, seed in cells})
    with (path / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "metric", "mean_pp", "cohort_se_pp"])
        for policy in ("fixed", "step_only", "history", "history_minus_step_only"):
            for metric in metrics:
                if policy == "history_minus_step_only":
                    values = [mean(cells["history", metric, s]) - mean(cells["step_only", metric, s])
                              for s in seeds]
                else:
                    values = [mean(cells[policy, metric, s]) for s in seeds]
                writer.writerow([policy, metric, 100*mean(values),
                                 100*stdev(values)/sqrt(len(values)) if len(values)>1 else ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget", dest="budget", type=int, choices=PRACTICE_BUDGETS, default=PRACTICE_BUDGET)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--validation-pairs", type=int, default=24, help="Matched sextets")
    parser.add_argument("--test-pairs", type=int, default=100, help="Matched sextets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if min(args.episodes, args.runs, args.validation_pairs, args.test_pairs) < 1:
        parser.error("Sample counts must be positive.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output_dir or Path("results") / f"substitution-{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    bank = FractionQuestionBank(args.seed)
    forms = {key: bank.assessment(f"substitution-{key}", 1 if key == "training" else 12)
             for key in ("pre", "training", "validation", "test")}
    fixed = FixedCurriculum(bank.actions)
    schedule = tuple(islice(cycle(fixed.sequence), args.budget))
    rng = Random(f"matched-cohort:{args.seed}")
    validation = [rng.randrange(2**32) for _ in range(args.validation_pairs)]
    test = [rng.randrange(2**32) for _ in range(args.test_pairs)]
    metadata = dict(vars(args), output_dir=str(path), actions=bank.actions,
                    schedule=schedule, thresholds=THRESHOLDS, fits={})
    with (path / "episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["training_seed", "student_seed", "policy", "weak_skill", "pace",
                         "own_gain", "sampled_gain", "pace_donor_gain", "skill_donor_1_gain",
                         "skill_donor_2_gain", "pace_loss", "weak_skill_loss", "actions"])
        for seed in range(args.seed, args.seed + args.runs):
            policies = train(bank, forms, schedule, args.episodes, seed)
            metadata["fits"][seed] = {}
            for name, policy in policies.items():
                scores = tune(policy, bank, forms, validation)
                metadata["fits"][seed][name] = dict(validation=scores, threshold=policy.threshold,
                                                    weights=policy.weights)
            for name, policy in dict(fixed=fixed, **policies).items():
                evaluate(bank, forms, policy, test, seed, name, writer, args.budget)
            print(f"Finished training seed {seed}", flush=True)
    summarize(path)
    (path / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
