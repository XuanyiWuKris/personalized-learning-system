"""Train and compare tutoring policies on matched synthetic student episodes."""

import argparse
from collections import Counter
from functools import partial
from random import Random
from statistics import mean

from mocks import PROFILES, MockQuestionBank, MockStudent
from policies import FixedCurriculum, QLearning, RecentAccuracy
from tutoring import TutoringEnv


def train(policy, environments, episodes, seed):
    """Learn one policy across both profiles without giving it the profile identity."""
    rng = Random(seed)
    for episode in range(episodes):
        env = rng.choice(environments)
        observation = env.reset(rng.randrange(2**32), measure_pretest=False)
        epsilon = 1.0 - 0.95 * episode / max(1, episodes - 1)
        for _ in range(env.practice_budget):
            action = policy.choose(observation, epsilon)
            next_observation, reward, done = env.step(action)
            policy.update(observation, action, reward, next_observation, done)
            observation = next_observation


def compare(
    practice_budget, episodes, evaluation_students, seed, runs, shape_reward,
    compare_probes=False, probe_interval=3, probe_scale=0.10,
):
    """Report paired learning gains and allocation of practice by student profile."""
    bank = MockQuestionBank()
    # Use distinct item sets with identical topic and difficulty coverage.
    pretest = bank.assessment("pretest", items_per_action=12)
    training_posttest = bank.assessment("training-posttest", items_per_action=12)
    evaluation_posttest = bank.assessment("evaluation-posttest", items_per_action=12)
    probes = bank.assessment("training-probe", items_per_action=1)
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
        for profile in PROFILES.values():
            student = MockStudent(profile)
            probe_score = partial(student.expected_score, probes) if mode in ("question", "block") else None
            training_envs[name].append(TutoringEnv(
                student, bank, pretest, training_posttest, practice_budget,
                shape_reward=mode == "streak", probe_score=probe_score, probe_block=mode == "block",
                probe_interval=probe_interval, probe_scale=probe_scale,
            ))
    evaluation_envs = {
        name: TutoringEnv(MockStudent(profile), bank, pretest, evaluation_posttest, practice_budget)
        for name, profile in PROFILES.items()
    }

    fixed = FixedCurriculum(bank.actions)
    adaptive = RecentAccuracy(next(iter(evaluation_envs.values())).difficulties)
    policy_names = (*training_modes, "Fixed curriculum", "Recent accuracy")
    scores = {(policy, profile): [] for policy in policy_names for profile in PROFILES}
    action_counts = {key: Counter() for key in scores}
    paired_gaps = {name: [] for name in policy_names[1:]}
    evaluation_rng = Random(f"evaluation:{seed}")

    for run in range(runs):
        training_seed = seed + run
        learners = []
        for name, mode in training_modes.items():
            learner = QLearning(bank.actions, training_seed, mode == "streak")
            train(learner, training_envs[name], episodes, training_seed)
            learners.append(learner)
        run_gaps = {name: [] for name in paired_gaps}
        for profile, env in evaluation_envs.items():
            for _ in range(evaluation_students):
                # Match the starting profile and random draws across all policies.
                student_seed = evaluation_rng.randrange(2**32)
                gains = []
                for name, policy in zip(policy_names, (*learners, fixed, adaptive)):
                    observation = env.reset(student_seed)
                    for _ in range(practice_budget):
                        action = policy.choose(observation)
                        action_counts[name, profile][action] += 1
                        observation, _, _ = env.step(action)
                    scores[name, profile].append((env.pre_score, env.post_score))
                    gains.append(env.post_score - env.pre_score)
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
    print(f"\n{'Policy':<{width}} {'Profile':<18} {'Pretest':>8} {'Post-test':>10} {'Gain (pp)':>10}")
    for (name, profile), results in scores.items():
        pretest_mean, posttest_mean = map(mean, zip(*results))
        print(f"{name:<{width}} {profile:<18} {pretest_mean:>8.1%} {posttest_mean:>10.1%} "
              f"{100 * (posttest_mean - pretest_mean):>+10.2f}")

    if compare_probes:
        print("\nMean held-out gains and paired differences vs terminal-reward Q-learning (pp)")
        print(f"{'Policy':<{width}} {'Mean gain':>10} {'Difference':>11}  Difference by training seed")
        for name in policy_names:
            gain = mean(post - pre for profile in PROFILES for pre, post in scores[name, profile])
            gaps = paired_gaps.get(name, [0.0] * runs)
            by_seed = ", ".join(f"{100 * gap:+.2f}" for gap in gaps)
            print(f"{name:<{width}} {100 * gain:>+10.2f} {100 * mean(gaps):>+11.2f}  {by_seed}")
    else:
        print("\nQ-learning gain minus baseline gain (percentage points, paired)")
        for name, gaps in paired_gaps.items():
            by_seed = ", ".join(f"{-100 * gap:+.2f}" for gap in gaps)
            print(f"  vs {name}: {-100 * mean(gaps):+.2f} overall [{by_seed} by training seed]")

    action_labels = [f"{topic}/{level}" for topic, level in bank.actions]
    print("\nPractice share by action")
    print(f"{'Policy':<{width}} {'Profile':<18} " + " ".join(f"{label:>15}" for label in action_labels))
    for (name, profile), counts in action_counts.items():
        shares = [counts[action] / counts.total() for action in bank.actions]
        print(f"{name:<{width}} {profile:<18} " + " ".join(f"{share:>15.1%}" for share in shares))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=15_000, help="Training episodes per seed")
    parser.add_argument("--evaluation-students", type=int, default=250, help="Per profile per seed")
    parser.add_argument("--seed", type=int, default=42, help="First training seed")
    parser.add_argument("--runs", type=int, default=3, help="Number of training seeds")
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
    compare(args.practice_budget, args.episodes, args.evaluation_students, args.seed,
            args.runs, args.shape_reward, args.compare_probe_rewards, args.probe_interval,
            args.probe_scale)


if __name__ == "__main__":
    main()
