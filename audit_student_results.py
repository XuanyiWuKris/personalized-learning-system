"""Replay schema-3 student logs without changing the source experiment records.

Usage: python -B audit_student_results.py results/<run-directory>
Diagnostics are consumed one trajectory at a time. The audit checks recorded
individuals, arithmetic items, state transitions, assessments, and summaries; it
does not establish real-world validity of the simulator or algorithm convergence.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

from question_bank import FractionQuestionBank
from student import DynamicsConfig, PopulationConfig, StudentParameters, StudentSimulator, sample_parameters
from tutoring import Question


class AuditError(ValueError):
    """A source record does not agree with its reproducible reconstruction."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def close(actual, expected, label):
    try:
        value = float(actual)
    except (ValueError, TypeError) as error:
        raise AuditError(f"{label}: expected a number, received {actual!r}") from error
    require(math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12),
            f"{label}: recorded {actual!r}, reconstructed {expected!r}")


def mapping_close(actual, expected, label):
    require(set(actual) == set(expected), f"{label}: skill names differ")
    for key, value in expected.items():
        close(actual[key], value, f"{label}[{key}]")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def trajectory_key(row, calibration):
    if calibration:
        return float(row["learning_scale"]), int(row["budget"]), row["policy"], row["student_id"]
    return row["episode_id"], row["policy"]


def summary_key(row, calibration):
    if calibration:
        return float(row["learning_scale"]), int(row["budget"]), row["policy"], row["profile"]
    return row["policy"], row["profile"], int(row["practice_budget"])


def build_forms(directory, config, calibration, demo):
    bank = FractionQuestionBank(seed=config.get("question_bank_seed", config["seed"]))
    if calibration:
        size = config["assessment_items_per_action"]
        pre = bank.assessment("calibration-pretest", size)
        post = bank.assessment("calibration-posttest", size)
        return bank, pre, post
    forms = defaultdict(list)
    for row in rows(directory / "assessments.csv"):
        forms[row["form"]].append(Question(
            row["question_id"], row["topic"], row["difficulty"],
            row["question_text"], row["reference_answer"],
        ))
    expected_names = (["demo-pretest", "demo-posttest"] if demo else
                      ["pretest", "training-posttest", "evaluation-posttest", "training-probe"])
    require(list(forms) == expected_names, "Assessment form names/order differ from the entry point")
    for name, questions in forms.items():
        size = 1 if name == "training-probe" else config["assessment_items_per_action"]
        require(tuple(questions) == bank.assessment(name, size), f"Assessment content differs: {name}")
    return bank, tuple(forms[expected_names[0]]), tuple(forms[expected_names[1] if demo else "evaluation-posttest"])


def load_students(directory, config, population, calibration, demo):
    individuals = {}
    paired = defaultdict(dict)
    metadata = config["profile_metadata"]
    for row in rows(directory / "students.csv"):
        identifier = row["student_id"]
        require(identifier not in individuals, f"Duplicate student ID: {identifier}")
        parameters = StudentParameters(
            json.loads(row["initial_mastery"]), json.loads(row["learning_rates"]),
            row["profile"], identifier, row["split"],
        )
        seed = int(row["student_seed"])
        reconstructed = sample_parameters(row["profile"], seed, row["split"], population)
        require(parameters.to_dict() == reconstructed.to_dict(), f"Parameter sampling differs: {identifier}")
        if calibration or demo:
            require(row["split"] == config["split"], f"Unexpected manifest split: {identifier}")
        else:
            require(row["split"] in config["student_splits"].values(), f"Unexpected manifest split: {identifier}")
        individuals[identifier] = (parameters, seed)
        info = metadata if demo else metadata[row["profile"]]
        pair_key = row["split"], info["weak_topic"], seed
        require(info["pace"] not in paired[pair_key], f"Duplicate pace in matched student pair: {pair_key}")
        paired[pair_key][info["pace"]] = parameters
    require(individuals, "Student manifest is empty")
    paired_count = 0
    for key, versions in paired.items():
        if len(versions) == 2:
            require(dict(versions["slow"].initial_mastery) == dict(versions["fast"].initial_mastery),
                    f"Slow/fast initial knowledge differs: {key}")
            require(all(versions["slow"].learning_rates[t] < versions["fast"].learning_rates[t]
                        for t in versions["slow"].learning_rates), f"Slow/fast rates are reversed: {key}")
            paired_count += 1
        elif not demo and key[0] != "train":
            raise AuditError(f"Missing slow/fast partner in held-out population: {key}")
    return individuals, paired_count


def expected_policies(config, calibration, demo):
    if calibration:
        return list(config["policies"])
    if demo:
        return [config["policy"]]
    result = ([config["default_policy"]] if "default_policy" in config else []) + ["Q-learning"]
    if config["compare_probe_rewards"]:
        result += ["Q-learning streak", "Probe per question", "Probe per block"]
    return result + ["Fixed curriculum", "Recent accuracy"]


def load_episodes(directory, config, individuals, calibration, demo):
    episodes = {}
    policies = expected_policies(config, calibration, demo)
    for row in rows(directory / "episodes.csv"):
        key = trajectory_key(row, calibration)
        require(key not in episodes, f"Duplicate episode: {key}")
        require(row["student_id"] in individuals, f"Student missing from manifest: {key}")
        parameters, seed = individuals[row["student_id"]]
        require(row["profile"] == parameters.profile_name and row["split"] == parameters.split
                and int(row["student_seed"]) == seed, f"Episode identity differs from manifest: {key}")
        require(row["policy"] in policies, f"Unknown policy: {key}")
        close(row["gain"], float(row["post_score"]) - float(row["pre_score"]), f"Episode gain: {key}")
        if not calibration:
            require(int(row["practice_budget"]) == config["practice_budget"], f"Practice budget differs: {key}")
            close(row["episode_return"], float(row["post_score"]), f"Evaluation return: {key}")
        episodes[key] = row
    require(episodes, "Episode table is empty")
    if calibration:
        conditions = {(float(s), name) for s in config["learning_scales"] for name in policies[:-1]}
        conditions.add((0.0, policies[-1]))
        expected = {(scale, budget, policy, identifier)
                    for identifier in individuals for budget in config["budgets"] for scale, policy in conditions}
        require(set(episodes) == expected, "Calibration conditions or individuals are missing/unexpected")
        require(len(individuals) == config["students_per_profile"] * len(config["profile_metadata"]),
                "Calibration student count differs from configuration")
    elif demo:
        require(len(episodes) == 1 and len(individuals) == 1, "Demo must contain one student and one episode")
        require(next(iter(episodes.values()))["policy"] == config["policy"], "Demo policy differs")
    else:
        matched = defaultdict(list)
        cohorts = defaultdict(dict)
        for row in episodes.values():
            matched[row["episode_id"]].append(row)
            require(row["split"] == config["evaluation_split"], "Evaluation episode has wrong split")
            training_seed = int(row["training_seed"])
            require(training_seed in config["training_seeds"], "Unexpected training seed")
            index = int(row["student_index"])
            require(0 <= index < config["evaluation_students"], "Student index outside evaluation cohort")
            cohort_key = row["profile"], index
            member = row["student_id"], row["student_seed"]
            previous = cohorts[cohort_key].setdefault(training_seed, member)
            require(previous == member, f"Policies do not share the same student: {cohort_key}")
        for key, group in matched.items():
            require({r["policy"] for r in group} == set(policies) and len(group) == len(policies),
                    f"Missing matched policy episode: {key}")
            require(len({(r["student_id"], r["student_seed"], r["pre_score"], r["training_seed"])
                         for r in group}) == 1, f"Matched episode identities/pretests differ: {key}")
        for key, cohort in cohorts.items():
            require(set(cohort) == set(config["training_seeds"]), f"Missing cohort training seed: {key}")
            require(len(set(cohort.values())) == 1, f"Evaluation cohort changed across training seeds: {key}")
        require(len(cohorts) == len(config["profile_metadata"]) * config["evaluation_students"],
                "Evaluation cohort size differs")
        require(len(episodes) == len(cohorts) * len(policies) * config["runs"], "Episode count differs")
    return episodes


def replay(directory, config, individuals, episodes, bank, pretest, posttest, dynamics, calibration):
    visited = set()
    diagnostic_count = step_count = no_learning_count = 0
    steps = iter(rows(directory / "steps.csv")) if not calibration else None
    for key, trace in groupby(rows(directory / "diagnostics.csv"), key=lambda row: trajectory_key(row, calibration)):
        require(key in episodes and key not in visited, f"Unexpected or noncontiguous diagnostic trajectory: {key}")
        visited.add(key)
        episode = episodes[key]
        parameters, seed = individuals[episode["student_id"]]
        budget = int(episode["budget"] if calibration else episode["practice_budget"])
        mechanism = replace(dynamics, learning_scale=float(episode["learning_scale"])) if calibration else dynamics
        student = StudentSimulator(parameters, dynamics=mechanism, record_diagnostics=True)
        student.reset(seed)
        bank.reset(seed + 1)
        pre_score = student.assess(pretest, seed + 2)
        expected_pre = student.expected_score(pretest)
        count = 0
        reward_sum = 0.0
        for count, row in enumerate(trace, 1):
            diagnostic_count += 1
            require(count <= budget and int(row["step"]) == count, f"Diagnostic step sequence differs: {key}")
            for name in ("profile", "split", "student_id", "student_seed"):
                require(row[name] == episode[name], f"Diagnostic {name} differs: {key}/{count}")
            question = bank.get_question(row["topic"], row["difficulty"])
            require(row["question_id"] == question.id, f"Diagnostic question seed/content differs: {key}/{count}")
            student.answer(question)
            reconstructed = student.diagnostics[-1].to_dict()
            require(int(row["correct"]) in (0, 1) and int(row["correct"]) == int(reconstructed["correct"]),
                    f"Simulated response differs: {key}/{count}")
            for name in ("probability_correct", "learning_gain"):
                close(row[name], reconstructed[name], f"{name}: {key}/{count}")
            for name in ("mastery_before", "mastery_after"):
                mapping_close(json.loads(row[name]), reconstructed[name], f"{name}: {key}/{count}")
            if steps is not None:
                step = next(steps, None)
                require(step is not None and trajectory_key(step, False) == key, f"Step/diagnostic ordering differs: {key}")
                for name in ("student_id", "split", "profile", "student_seed", "training_seed", "student_index",
                             "practice_budget", "step", "question_id", "topic", "difficulty", "correct"):
                    expected = row[name] if name in row else episode[name]
                    require(step[name] == expected, f"steps.csv {name} differs: {key}/{count}")
                require(step["question_text"] == question.text and step["reference_answer"] == question.reference_answer,
                        f"Logged arithmetic content differs: {key}/{count}")
                require(int(step["done"]) == int(count == budget), f"Termination flag differs: {key}/{count}")
                close(step["reward"], student.assess(posttest, seed + 3) if count == budget else 0.0,
                      f"Evaluation reward: {key}/{count}")
                reward_sum += float(step["reward"])
                step_count += 1
        require(count == budget, f"Incomplete diagnostic trajectory: {key}, {count}/{budget}")
        post_score = student.assess(posttest, seed + 3)
        expected_post = student.expected_score(posttest)
        close(episode["pre_score"], pre_score, f"Replayed pretest: {key}")
        close(episode["post_score"], post_score, f"Replayed post-test: {key}")
        if calibration:
            for name, value in (("expected_pre_score", expected_pre), ("expected_post_score", expected_post),
                                ("expected_gain", expected_post - expected_pre),
                                ("mean_learning_rate", mean(parameters.learning_rates.values()))):
                close(episode[name], value, f"{name}: {key}")
            for name, value in (("initial_mastery", parameters.initial_mastery),
                                ("learning_rates", parameters.learning_rates), ("final_mastery", student.mastery)):
                mapping_close(json.loads(episode[name]), value, f"Episode {name}: {key}")
            if mechanism.learning_scale == 0:
                require(student.mastery == dict(parameters.initial_mastery), f"No-learning mastery changed: {key}")
                close(expected_post - expected_pre, 0.0, f"No-learning expected gain: {key}")
                no_learning_count += 1
        else:
            close(episode["episode_return"], reward_sum, f"Replayed episode return: {key}")
    require(visited == set(episodes), "Episodes are missing complete diagnostic traces")
    if steps is not None:
        require(next(steps, None) is None, "steps.csv contains extra records")
    if calibration:
        require(no_learning_count == len(individuals) * len(config["budgets"]), "No-learning controls are incomplete")
    return diagnostic_count, step_count, no_learning_count


def check_summaries(directory, config, individuals, episodes, posttest, dynamics, calibration, demo):
    groups = defaultdict(list)
    for episode in episodes.values():
        groups[summary_key(episode, calibration)].append(episode)
    ceiling = None
    if calibration:
        parameters, _ = next(iter(individuals.values()))
        reference = StudentSimulator(parameters, dynamics=dynamics)
        reference.reset(0)
        reference.mastery = dict.fromkeys(parameters.initial_mastery, 1.0)
        ceiling = reference.expected_score(posttest)
    visited = set()
    for row in rows(directory / "summary.csv"):
        key = summary_key(row, calibration)
        require(key in groups and key not in visited, f"Unexpected/duplicate summary: {key}")
        visited.add(key)
        group = groups[key]
        means = {
            "mean_pre_score": mean(float(e["pre_score"]) for e in group),
            "mean_post_score": mean(float(e["post_score"]) for e in group),
            "mean_gain": mean(float(e["gain"]) for e in group),
        }
        if calibration:
            require(row["split"] == config["split"] and int(row["students"]) == len(group),
                    f"Calibration summary identity/count differs: {key}")
            means.update({
                "mean_expected_pre_score": mean(float(e["expected_pre_score"]) for e in group),
                "mean_expected_post_score": mean(float(e["expected_post_score"]) for e in group),
                "mean_expected_gain": mean(float(e["expected_gain"]) for e in group),
                "response_model_score_ceiling": ceiling,
                "mean_gap_to_score_ceiling": ceiling - mean(float(e["expected_post_score"]) for e in group),
            })
            for field, source in (("std_expected_gain", "expected_gain"), ("std_gain", "gain")):
                if len(group) > 1:
                    means[field] = stdev(float(e[source]) for e in group)
                else:
                    require(row[field] == "", f"Single-student standard deviation must be blank: {key}")
        else:
            require(int(row["episodes"]) == len(group), f"Summary episode count differs: {key}")
            require(int(row["training_runs"]) == (0 if demo else config["runs"]), f"Summary run count differs: {key}")
            reference_policy = config["policy"] if demo else config.get("default_policy", "Q-learning")
            require(row["reference_policy"] == reference_policy, f"Reference policy differs: {key}")
            gaps = [float(e["gain"]) - float(episodes[(e["episode_id"], reference_policy)]["gain"]) for e in group]
            means["paired_gain_vs_reference"] = mean(gaps)
            by_seed = defaultdict(list)
            for episode in group:
                by_seed[episode["training_seed"]].append(float(episode["gain"]))
            if len(by_seed) > 1:
                means["std_gain_by_training_seed"] = stdev(mean(gains) for gains in by_seed.values())
            else:
                require(row["std_gain_by_training_seed"] == "", f"Single-run standard deviation must be blank: {key}")
        for field, expected in means.items():
            close(row[field], expected, f"Summary {field}: {key}")
    require(visited == set(groups), "Summary groups are missing")
    return len(visited)


def audit(directory, *, force=False, skip_source_check=False):
    directory = Path(directory).resolve()
    output = directory / "audit.json"
    require(force or not output.exists(), f"Audit already exists: {output}; use --force to replace only audit.json")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    require(config.get("schema_version") == 3 and config.get("status") == "complete", "Expected a complete schema-3 run")
    source_dir = Path(__file__).resolve().parent
    source_hashes = config.get("source_sha256", {})
    require(source_hashes, "Source hash manifest is empty")
    mismatches = []
    for name, expected in source_hashes.items():
        require(Path(name).name == name, f"Unexpected source path: {name}")
        path = source_dir / name
        if not path.is_file() or digest(path) != expected:
            mismatches.append(name)
    require(skip_source_check or not mismatches, f"Current source hashes differ: {', '.join(mismatches)}")
    calibration = "students_per_profile" in config
    demo = "training_episodes" in config
    population = PopulationConfig(**config.get("population", config.get("student_population", {})))
    dynamics = DynamicsConfig(**config.get("dynamics", config.get("student_dynamics", {})))
    individuals, pair_count = load_students(directory, config, population, calibration, demo)
    episodes = load_episodes(directory, config, individuals, calibration, demo)
    bank, pretest, posttest = build_forms(directory, config, calibration, demo)
    diagnostic_count, step_count, control_count = replay(
        directory, config, individuals, episodes, bank, pretest, posttest, dynamics, calibration,
    )
    summary_count = check_summaries(directory, config, individuals, episodes, posttest, dynamics, calibration, demo)
    for field, actual in (("student_rows", len(individuals)), ("episode_rows", len(episodes)),
                          ("diagnostic_rows", diagnostic_count)):
        if field in config:
            require(config[field] == actual, f"Configuration {field} differs from records")
    inputs = [directory / "config.json", *sorted(directory.glob("*.csv"))]
    result = {
        "status": "passed", "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_directory": str(directory), "kind": "calibration" if calibration else "demo" if demo else "experiment",
        "student_count": len(individuals), "episode_count": len(episodes), "diagnostic_count": diagnostic_count,
        "step_count": step_count, "summary_count": summary_count, "matched_slow_fast_pairs": pair_count,
        "source_hashes_match": not mismatches, "source_check_skipped": skip_source_check,
        "source_hash_mismatches": mismatches, "sampled_parameters_match": True,
        "replayed_scores_match": True, "trace_consistency": True,
        "no_learning_control_passed": True if calibration else None, "no_learning_episode_count": control_count,
        "summary_recomputed": True, "data_sha256": {path.name: digest(path) for path in inputs},
        "auditor_sha256": digest(Path(__file__)),
        "scope": "Reproducibility and log integrity; not real-student validity or RL convergence.",
    }
    with output.open("w" if force else "x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="Replace audit.json; never alter experiment records")
    parser.add_argument("--skip-source-check", action="store_true", help="Allow legacy source hash mismatches and record them")
    args = parser.parse_args()
    try:
        result = audit(args.results_dir, force=args.force, skip_source_check=args.skip_source_check)
    except (AuditError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Audit failed: {error}", file=sys.stderr)
        return 1
    print(f"Audit passed: {result['student_count']} students, {result['episode_count']} episodes, "
          f"{result['diagnostic_count']} diagnostic steps; source hashes match={result['source_hashes_match']}")
    print(f"Saved: {Path(args.results_dir).resolve() / 'audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
