"""Select fraction difficulty from estimated mastery and test the effect of pace on that estimate."""

import argparse
import csv
import json
from collections import defaultdict
from math import exp
from pathlib import Path
from statistics import mean, stdev

from config import DIFFICULTIES, TOPICS
from question_bank import FractionQuestionBank
from student import DynamicsConfig, PopulationConfig, StudentSimulator
from substitution import SubstitutionPolicy, matched_students
from tutoring import TutoringEnv

DYNAMICS = DynamicsConfig()
LEVELS = dict(DYNAMICS.difficulty_values)
POPULATION = PopulationConfig()


def relative_growth(mastery, difficulty):
    # The learning-rate multiplier is common to all difficulties at the current mastery.
    gap = (LEVELS[difficulty] - mastery - DYNAMICS.learning_offset) / DYNAMICS.learning_width
    return (1 - mastery) * exp(-0.5 * gap**2)


class MasteryTutor:
    def __init__(self, topic_policy, pace=None, hard_confidence=0.0):
        self.topic_policy = topic_policy
        slow, fast = mean(POPULATION.slow_rate_range), mean(POPULATION.fast_rate_range)
        self.rate = {None: (slow + fast) / 2, "slow": slow, "fast": fast}[pace]
        self.hard_confidence = hard_confidence

    def reset(self):
        # All three weak-skill hypotheses start equally likely for every learner.
        weak, strong = mean(POPULATION.weak_mastery_range), mean(POPULATION.strong_mastery_range)
        self.states = [{topic: weak if topic == hypothesis else strong for topic in TOPICS}
                       for hypothesis in TOPICS]
        self.weights = [1 / len(TOPICS)] * len(TOPICS)
        self.previous_action = None

    def update(self, topic, difficulty, correct):
        for i, state in enumerate(self.states):
            m = state[topic]
            p = 1 / (1 + exp((LEVELS[difficulty] - m) / DYNAMICS.response_temperature))
            self.weights[i] *= p if correct else 1 - p  # Evidence uses pre-question mastery.
            state[topic] = min(1, m + self.rate * relative_growth(m, difficulty))
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

    def difficulty(self, topic):
        # Rank difficulties by posterior expected mastery growth. Pace is absent here.
        scores = dict.fromkeys(DIFFICULTIES, 0.0)
        hard_ready = 0.0
        for weight, state in zip(self.weights, self.states):
            gains = {d: relative_growth(state[topic], d) for d in DIFFICULTIES}
            for d in DIFFICULTIES:
                scores[d] += weight * gains[d]
            if max(gains, key=gains.get) == "hard":
                hard_ready += weight
        if hard_ready < self.hard_confidence:
            scores.pop("hard")
        return max(scores, key=scores.get)

    def choose(self, observation):
        if observation.step == 0:
            self.reset()
        else:
            self.update(*self.previous_action, observation.previous_correct)
        topic, _ = self.topic_policy.choose(observation)
        self.previous_action = topic, self.difficulty(topic)
        return self.previous_action


def compare(budget, root, output):
    # Restore the fitted blind selector and match exactly the former test student/action draws.
    base = json.loads((root / f"substitution-{budget}" / "config.json").read_text())
    lookup = {}
    with (root / f"pace-reveal-{budget}" / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            if row["reveal"] in ("never", "start"):
                key = int(row["training_seed"]), int(row["student_seed"]), row["weak_skill"], row["pace"]
                lookup[key, row["reveal"]] = (list(map(int, row["actions"].split())), float(row["gain"]))
    bank = FractionQuestionBank(base["seed"])
    forms = {k: bank.assessment(f"substitution-{k}", 1 if k == "training" else 12)
             for k in ("pre", "training", "validation", "test")}
    actions = bank.actions
    assert tuple(map(tuple, base["actions"])) == actions
    selectors = {}
    for seed, fit in base["fits"].items():
        model = fit["history"]
        selector = SubstitutionPolicy(actions, list(map(tuple, base["schedule"])), model["weights"], True)
        selector.threshold = model["threshold"]
        selectors[int(seed)] = selector

    output.mkdir(parents=True, exist_ok=False)
    cells = defaultdict(list)
    with (output / "episodes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training_seed","student_seed","weak_skill","pace","policy","gain_pp",
                    "sampled_gain_pp","hard","hard_on_initially_weak","premature_hard","actions"])
        for (key, reveal), (blind_path, blind_score) in lookup.items():
            if reveal != "never":
                continue
            seed, student_seed, weak, pace = key
            params = matched_students(student_seed, "test")[weak, pace]
            selector = selectors[seed]
            reveal_path, reveal_score = lookup[key, "start"]
            policies = {"blind": selector, "direct_reveal": None, "mastery": MasteryTutor(selector, pace),
                        "pooled_rate": MasteryTutor(selector), "guarded": MasteryTutor(selector, pace, 0.70),
                        "always_hard": None}
            for name, policy in policies.items():
                student = StudentSimulator(params)
                env = TutoringEnv(student, bank, forms["pre"], forms["test"], budget, record_steps=False)
                obs = env.reset(student_seed)
                pre = student.expected_score(forms["pre"])
                sequence = []
                hard = hard_weak = premature = 0
                for t in range(budget):
                    if name == "direct_reveal":
                        action = actions[reveal_path[t]]
                    elif name == "always_hard":
                        action = selector.choose(obs)[0], "hard"
                    else:
                        action = policy.choose(obs)
                    topic, level = action
                    if level == "hard":
                        hard += 1
                        hard_weak += topic == weak
                        # Hidden mastery is read only by this evaluation diagnostic.
                        optimal = max(DIFFICULTIES, key=lambda d: relative_growth(student.mastery[topic], d))
                        premature += optimal != "hard"
                    sequence.append(actions.index(action))
                    obs, _, _ = env.step(action)
                gain = 100 * (student.expected_score(forms["test"]) - pre)
                if name == "blind":
                    assert sequence == blind_path and abs(gain - 100*blind_score) < 1e-9
                if name == "direct_reveal":
                    assert abs(gain - 100*reveal_score) < 1e-9
                sampled = 100 * (env.post_score - env.pre_score)
                w.writerow([*key, name, gain, sampled, hard, hard_weak, premature, " ".join(map(str,sequence))])
                cells[pace,name,student_seed].append((gain,sampled,hard,hard_weak,premature))

    # Pair by student and average within each cohort block before estimating uncertainty.
    seeds = sorted({s for _,_,s in cells})
    with (output / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pace","policy","expected_gain_pp","sampled_gain_pp","hard","hard_on_initially_weak",
                    "premature_hard","vs_blind_pp","se_vs_blind","vs_direct_pp","se_vs_direct"])
        for pace in ("slow","fast"):
            for name in policies:
                stats = [list(map(mean, zip(*cells[pace,name,s]))) for s in seeds]
                contrasts = []
                for ref in ("blind","direct_reveal"):
                    paired = [v[0] - mean(r[0] for r in cells[pace,ref,s]) for s,v in zip(seeds,stats)]
                    contrasts += [mean(paired), stdev(paired)/len(paired)**0.5]
                w.writerow([pace,name,*map(mean,zip(*stats)),*contrasts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget", type=int, choices=(18,27), required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    compare(args.practice_budget, args.results, args.output_dir)
