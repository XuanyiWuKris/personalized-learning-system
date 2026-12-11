"""Replay saved pace-disclosure schedules and attribute expected gain by skill and difficulty."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from config import DIFFICULTIES, TOPICS
from student import StudentSimulator
from substitution import matched_students
from tutoring import Question


def score_contribution(student, topic):
    # Nine equally weighted skill/difficulty cells sum to the overall score in pp.
    return sum(student.probability_correct(topic, d) for d in DIFFICULTIES) * 100 / 9


def analyze(root, writer):
    parameters = lru_cache(None)(matched_students)
    for budget in (18, 27):
        config = json.loads((root / f"substitution-{budget}" / "config.json").read_text())
        items = [Question(str(i), *action) for i, action in enumerate(config["actions"])]
        hard_items = {q.topic: q for q in items if q.difficulty == "hard"}
        counts, gains, patched = (defaultdict(Counter) for _ in range(3))
        group_sizes = Counter()
        with (root / f"pace-reveal-{budget}" / "episodes.csv").open() as f:
            for row in csv.DictReader(f):
                seed = int(row["student_seed"])
                weak, pace = row["weak_skill"], row["pace"]
                group = pace, row["reveal"]
                group_sizes[group] += 1
                params = parameters(seed, "test")[weak, pace]
                actual, edited = StudentSimulator(params), StudentSimulator(params)
                actual.reset(seed)
                edited.reset(seed)
                total_gain = 0.0
                for step, action in enumerate(map(int, row["actions"].split()), 1):
                    q = items[action]
                    role = "weak" if q.topic == weak else "strong"
                    # Replay the observed schedule and the same schedule with one difficulty rule.
                    replacement = hard_items[q.topic] if role == "strong" and q.difficulty == "medium" else q
                    before = score_contribution(actual, q.topic)
                    edited_before = score_contribution(edited, q.topic)
                    actual.answer(q)
                    edited.answer(replacement)
                    gain = score_contribution(actual, q.topic) - before
                    total_gain += gain
                    cell = (step, q.topic, role, q.difficulty)
                    counts[group][cell] += 1
                    gains[group][cell] += gain
                    patched[group][cell] += score_contribution(edited, q.topic) - edited_before
                assert abs(total_gain - 100 * float(row["gain"])) < 1e-8
        # Contributions sum across cells to the group mean. Difficulty is the original label.
        for group, n in sorted(group_sizes.items()):
            assert n == 1500 and sum(counts[group].values()) == n * budget
            for cell, count in sorted(counts[group].items()):
                writer.writerow([budget, *group, *cell, n, count/n, gains[group][cell]/n,
                                 patched[group][cell]/n])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["budget", "pace", "reveal", "question_number", "skill", "starting_skill",
                         "original_difficulty", "trajectories", "questions_per_student",
                         "gain_contribution_pp", "edited_gain_contribution_pp"])
        analyze(args.results, writer)
