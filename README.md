# Personalized Learning System

A three-person project for a 6000-level introductory reinforcement learning course. We test whether a tutoring policy gives students with different needs different practice sequences, and whether those sequences improve learning under the same question budget.

The main experiment candidate is **three fraction skills, three difficulty levels, and 18 practice questions**. Budget comparisons use 9, 18, and 27 questions. Six population groups cross the weakest skill with slow/fast learning; each group contains sampled individuals with different initial mastery and learning rates. The simulator is explicit and reproducible, and its assumptions are assessed separately from RL effectiveness.

## Workspace layout

| File | Responsibility |
| --- | --- |
| `config.py` | Shared skills, difficulty labels, practice budgets, and starting experiment sizes. |
| `tutoring.py` | Shared question and response types, plugin interfaces, observations, episode budget, and reward. |
| `question_bank.py` | Nine fraction exercise classes, exact reference answers, equivalent-answer grading, and held-out content splits. |
| `student.py` | Parameterized student dynamics, individual sampling, split identities, and hidden-state diagnostics. |
| `mocks.py` | Original fixed students and symbolic bank retained as regression baselines; six population labels. |
| `policies.py` | Tabular Q-learning, a fixed curriculum, and a recent-accuracy heuristic. |
| `experiment.py` | Training, matched evaluation, and persistent raw/summary results. |
| `calibrate.py` | Compare mock learning dynamics across 9/18/27 questions before final training. |
| `demo.py` | One readable pretest -> 18-question practice -> post-test run with full question/answer logs. |
| `audit_student_results.py` | Stream and replay saved student parameters, question draws, hidden transitions, scores, and summary statistics. |
| `test_system.py` | Check assessment isolation, episode accounting, and reproducible result exports. |
| `test_question_bank.py` | Independently recompute exact answers, check difficulty rules, and verify content separation. |
| `test_student.py` | Check population sampling, behavioral invariants, stochastic calibration, and diagnostic isolation. |
| `test_calibration.py` | Recover calibration summaries and verify matched individuals and the no-learning control. |
| `requirements.txt` | Runtime requirements. The project uses Python 3.10+ and its standard library. |

The student simulator handles answers and learning. The prompt generator supplies questions within the exam scope. The outer loop passes the policy's choice to the generator, passes the resulting question to the simulator, and returns the next observation and reward.

## Run the experiment

Use Python 3.10 or later. There are no packages to install. Start by checking integration and calibrating the simulator:

```powershell
python -B -m unittest -v
python -B demo.py
python -B calibrate.py --students 100
python -B experiment.py --episodes 200 --evaluation-students 5 --runs 1 --evaluation-split validation
```

The short training command is a smoke check, not a final result. After reviewing the calibration data, train the policies:

```powershell
python -B experiment.py --evaluation-split validation
python -B experiment.py --shape-reward --evaluation-split validation
python -B experiment.py --compare-probe-rewards --evaluation-split validation
```

Train each budget separately rather than extending a Q-table learned for another horizon:

```powershell
foreach ($budget in 9, 18, 27) {
    python -B experiment.py --practice-budget $budget --evaluation-split validation
}
```

If Conda is installed in your Windows home directory and its command is unavailable in PowerShell, invoke that environment's interpreter directly.

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -B experiment.py
```

The defaults are 18 practice questions per student, 15,000 training episodes per seed, and 250 evaluation students per profile per seed. Five training seeds start at 42. The training budget is a starting point, not evidence of convergence. Use `--help` for the full list of options.

Use `--evaluation-split validation` when selecting settings. After freezing the model and algorithm settings, use `--evaluation-split test` for final evaluation (the CLI default). Training always samples from `train`. The three split namespaces generate independent IID parameter samples; they do not establish out-of-distribution generalization. `--learning-scale` changes the simulator's learning multiplier for sensitivity checks.

Every experiment creates a fresh directory under `results/` containing:

| Output | Contents |
| --- | --- |
| `config.json` | Settings, profile parameters, seeds, Python version, source hashes, and completion status. |
| `steps.csv` | Every evaluation question's ID, skill, difficulty, text, exact reference answer, correctness, reward, and termination flag. |
| `assessments.csv` | Actual pretest, post-test, and probe questions with their reference answers and form names. |
| `students.csv` | Unique sampled student IDs, split, seed, initial mastery, and learning rates; includes training and evaluation individuals. |
| `diagnostics.csv` | Evaluation-only hidden-state traces: correctness probability and mastery before/after each practice question. |
| `episodes.csv` | Matched student identities, pre/post scores, score gain, and evaluation episode return. |
| `summary.csv` | Per-policy/per-profile means, paired gain differences, and variation across training seeds. |

Use `--output-dir results/my-run` to name a new directory. Existing directories are rejected. Scores and gains in CSV files use fractions, so `0.05` is five percentage points. `episode_id` identifies a matched student across policies; `(episode_id, policy)` identifies one trajectory. `student_id` joins records to the parameter manifest. Evaluation rewards are terminal post-test scores for every policy, including policies trained with reward shaping. Training transitions are not exported. Parameter manifests and diagnostic traces are privileged analysis data, never policy observations.

`demo.py` samples a single validation student and uses a fixed curriculum by default, covering all nine skill/difficulty pairs twice. It uses separate 18-item pretest and post-test forms and saves the same seven files. Use `--policy recent` for the feedback-based heuristic or `--profile "fraction_divide support (fast)"` for another profile. It performs no RL training. The simulator produces correctness flags, not numeric submitted answers; reference answers in the logs are grading metadata.

Calibration produces its own `config.json`, `students.csv`, `episodes.csv`, `summary.csv`, and `diagnostics.csv`. By default it tests 100 sampled individuals per group at budgets 9/18/27, learning multipliers 0.75/1/1.25, and fixed/random/recent-accuracy policies. A fixed-curriculum, zero-learning control is run once per budget. This totals 600 individuals, 18,000 matched episodes, and 324,000 diagnostic steps. The trajectory key is `(learning_scale, budget, policy, student_id)`.

Calibration uses `validation` by default. The same sampled parameters and practice-answer seed are reused across all conditions, and slow/fast versions share initial knowledge within each weak-skill group. The zero-learning control must preserve mastery and expected score exactly; sampled pre/post scores can still differ because assessments use independent random draws. Standard deviations in calibration describe individual variation, while `experiment.py` also reports variation of mean gain across training seeds. Expected scores and the mastery=1 score ceiling are simulator diagnostics, not real-student evidence or a guarantee of attainable performance within a practice budget.

After any schema-3 demo, experiment, or calibration run, execute `python -B audit_student_results.py results/your-run` using its actual output directory. The auditor replays all individual parameters, question draws, response probabilities, answers, mastery transitions, and assessments, then recovers the summary means and standard deviations. It writes `audit.json` only after every check passes and never changes the raw records. Use `--force` to replace an existing audit only. Source hashes must match by default; `--skip-source-check` explicitly records any mismatch for older runs.

The first full parameterized calibration is saved in [this result directory](results/calibration-20261210T234314Z-22cde690). At the baseline learning multiplier of 1.0, the fixed curriculum gives the following mean **expected** post-test scores (100 individuals in each of six groups, averaged over weak-skill directions):

| Practice budget | Slow learners | Fast learners |
| --- | ---: | ---: |
| 9 | 64.49% | 77.29% |
| 18 | 73.09% | 83.61% |
| 27 | 78.22% | 86.42% |

All 1,800 zero-learning control episodes preserve mastery and expected score exactly. At baseline scale with 18 questions, individual fixed-curriculum expected scores range from 68.37% to 85.46%, below the response-model ceiling of about 93.33%. These checks show that the configured simulator distinguishes pace and leaves learning headroom; they do not establish real-world validity or RL superiority. The same directory contains all 18,000 sensitivity episodes and their diagnostics.

## Skill and item scope

Use a single fraction-arithmetic unit with three separately tracked skills. This scope is consistent with the fraction-operation categories in [Illustrative Mathematics](https://tasks.illustrativemathematics.org/content-standards/5/NF) and [Khan Academy Arithmetic](https://www.khanacademy.org/math/arithmetic). `FractionQuestionBank` implements the following rule-based levels; they are not human-calibrated difficulty estimates:

| Skill ID | Easy | Medium | Hard |
| --- | --- | --- | --- |
| `fraction_add_subtract` | Same denominators, e.g. `1/5 + 2/5` | Different denominators with a multiple relationship, at most 12, e.g. `1/3 + 1/6` | Neither denominator divides the other; LCM at least 24, e.g. `5/7 - 2/9` |
| `fraction_multiply` | Unit fractions, e.g. `1/2 * 1/3` | At least one non-unit fraction and at most one cross-cancellation direction, e.g. `2/3 * 3/5` | Both cross-cancellation directions, e.g. `7/12 * 9/14` |
| `fraction_divide` | Different unit fractions, e.g. `1/2 / (1/3)` | At least one non-unit fraction and at most one cancellation direction after inversion, e.g. `2/3 / (3/4)` | Both cancellation directions, different numerators/denominators, noninteger quotient, e.g. `7/12 / (14/15)` |

Every operand is a reduced positive proper fraction. Medium operands use denominators up to 12; easy and hard pools use denominators up to 20 to leave enough distinct items for assessments and practice. Results may be improper fractions or integers. Subtraction is positive, and division excludes equal operands. Addition/subtraction alternate separately for each difficulty, giving an even split when the count is even. Each item has one target operation; word problems, mixed operations, and mixed-number notation are excluded.

Answers are computed with `fractions.Fraction` and stored as minimal exact strings in `question.reference_answer`. `bank.check_answer(question, submitted)` accepts mathematically equivalent fraction strings, decimal strings, integers, and `Fraction` values; malformed inputs, booleans, and binary floats are rejected. For example, `"6/8"` and `"0.75"` both match a reference answer of `"3/4"`. No `eval` is used.

Build every assessment form before drawing practice questions. Forms reserve actual expressions, and all practice pools exclude them. Swapping operands of addition or multiplication does not create distinct content. Reusing a form name with the same size returns its cached form; changing its size or adding a new form after practice starts raises an error. `FractionQuestionBank(seed=42)` controls the forms, while `reset(seed)` controls reproducible practice draws. Each action draws without replacement within an episode; exhaustion raises an error instead of silently repeating items. The default three 12-item-per-action forms plus probes leave enough items for all 27 practice questions to target any single action.

The main simulator tracks skills independently as a simplifying assumption. It does not model shared prerequisites, transfer between multiplication and division, or teaching modalities. Do not claim that these effects have been evaluated.

## Student model and population

`StudentSimulator` implements the existing `reset`, `answer`, `assess`, and `expected_score` interfaces. It can sample a population member from a profile name on each reset, or replay a fixed `StudentParameters` object. Configurations and individual parameters export to plain JSON; for example, reconstruct a saved individual with `StudentParameters(**saved_parameters)` and its dynamics with `DynamicsConfig(**saved_dynamics)`.

For targeted skill mastery `m`, difficulty value `d`, and response temperature `tau`, correctness is sampled from `sigmoid((m - d) / tau)`. After feedback, only the practiced skill changes:

```text
matching = exp(-0.5 * ((d - m - learning_offset) / learning_width)^2)
next_m = clip(m + learning_scale * student_rate * (1 - m) * matching, 0, 1)
```

Default values are `tau=0.15`, difficulty values `0.25/0.50/0.75`, learning offset `0.08`, width `0.20`, and scale `1.0`. These are modeling assumptions, not parameters fitted to real students. Every practice question includes feedback, so a sampled incorrect response can still lead to learning. A zero learning scale disables learning. Assessments and expected-score probes never teach or consume practice randomness.

| Population parameter | Distribution |
| --- | --- |
| Initial mastery of the weak skill | Uniform `[0.16, 0.28]` |
| Initial mastery of each other skill | Uniform `[0.60, 0.72]` |
| Slow student's learning rate | Uniform `[0.12, 0.16]` |
| Fast student's learning rate | Uniform `[0.24, 0.32]` |

The learning rate is sampled independently from mastery and applies to all skills of that individual. For the same seed, weak skill, and split, slow/fast versions share exactly the same initial mastery and differ in pace. Parameters, practice answers, and assessment draws use separate random streams. `reset(seed)` restores the corresponding individual and answer stream; it also clears diagnostic history. All training seeds are evaluated against the same held-out individuals, so variation across training seeds is conditional on a fixed evaluation cohort.

Set `record_diagnostics=True` to collect immutable snapshots in `student.diagnostics`. Each record exports through `.to_dict()` and contains `probability_correct`, correctness, and full mastery before/after the question. `diagnostic_state()` returns a defensive copy for audits. Diagnostic collection does not affect responses or learning, and none of these hidden fields is added to `Observation`. Reference answers are not used to sample correctness: the student model currently treats items in the same skill/difficulty pair as equally difficult.

## Integrate the student simulator and prompt generator

Create a `TutoringEnv(student, generator, pretest, posttest, practice_budget)` for each student configuration. Training and final evaluation should use distinct post-test forms. The environment uses the following contracts, which are implemented by the mocks.

| Component | Contract |
| --- | --- |
| Student simulator | `reset(seed)` restores the initial student state and initializes the practice random stream. `answer(question)` returns `Response(correct=...)` and applies any practice learning. `assess(questions, seed)` returns a score in `[0, 1]` without changing familiarity, practice RNG, or other student state. |
| Prompt generator | `actions` lists the available `(topic, difficulty)` pairs with each topic's difficulty labels in increasing order. `reset(seed)` starts a new episode, and `get_question(topic, difficulty)` returns a matching `Question`. |
| Question | `id`, `topic`, `difficulty`, `text`, and `reference_answer` are strings. The last two default to empty for older symbolic plugins. Reference answers are grading/logging metadata and are absent from policy observations. |
| Environment | `reset(seed)` returns the first observation. `step(action)` returns `(observation, reward, done)`. The budget and final reward are controlled here. |

The environment and policies derive their action spaces from the generator. The experiment, calibration, and demo entry points use `FractionQuestionBank` with sampled `StudentSimulator` individuals. The mathematical bank supports the three defined fraction skills and difficulty levels. The original `MockStudent` and generic `MockQuestionBank` remain available for regression checks; replacing the scope requires a compatible question generator and student parameters.

The generator supplies the skill/difficulty pair selected by the policy. It must not override the RL action with a fixed curriculum. `env.history` records the current episode's public question events and is cleared on reset. `record_steps=False` disables this recording without changing episode behavior; training uses this option. Logging does not add mastery, profile labels, or assessment scores to policy observations.

The evaluation loop needs a policy with a `choose(observation)` method. To try another learning algorithm, implement that method and supply its training routine in place of the Q-learning routine in `experiment.py`. The environment and baselines can be reused.

## Experiment design

- **Students.** Individuals are sampled within the six weak-skill/pace groups using the distributions above. Every evaluation policy receives the same individual's parameters and random draws. Slow/fast versions additionally share initial knowledge, and final evaluation uses a different split namespace from training. The fixed profiles in `mocks.py` are retained only as original regression baselines.
- **Observations.** The policy receives practice history and the number of questions already used. Q-learning uses the latest difficulty and correctness for each topic. The shaped-reward version also tracks whether the preceding answer was correct. The assessment scores, profile label, learning rate, and simulator mastery are absent from the observation.
- **Policies.** Q-learning uses epsilon-greedy exploration, a learning rate of 0.10, and an undiscounted return. Its exploration rate decays from 1.00 to 0.05. The fixed curriculum interleaves topics and cycles through difficulties. The adaptive heuristic tries each topic, prioritizes the topic with the lowest accuracy over its last three attempts, and adjusts that topic's difficulty up after a correct answer or down after an incorrect one.
- **Reward.** By default, practice reward is zero until the final step, which returns the training post-test score. With `--shape-reward`, every correct practice answer earns 0.02, and every correct answer that immediately follows another correct answer also incurs a 0.03 penalty. The terminal step still includes the post-test score. The streak penalty applies across topics.
- **Assessment.** The pretest, training post-test, and final evaluation post-test have separate IDs and actual expressions, with the same coverage of 12 items per topic/difficulty pair. Practice excludes these expressions and the probes. The current mock student still assigns the same response probability to all items within a pair, regardless of the arithmetic expression; introducing mathematical content does not validate item-level difficulty or real-student generalization. Assessments use independent randomness and leave the student unchanged. All policies share the forms, profile, question budget, and evaluation seeds within each comparison.

## Expected-score probe rewards

The comparison command trains two additional Q-learning policies with identical observations and training budgets. The mock simulator estimates the expected score by averaging its correctness probabilities over a fixed set of training probes, with one item per topic and difficulty pair. This estimate leaves the student and its random state untouched. The probe items are separate from the pretest and both post-test forms.

- **Probe per question.** At each nonterminal checkpoint, score immediately before and after that question to credit only its gain.
- **Probe per block.** Score at reset and after each nonterminal checkpoint. Compare each reading with the previous checkpoint to credit the full block's gain.

The defaults are `--probe-interval 3` and `--probe-scale 0.10`. With an 18-question budget, bonuses occur on questions 3, 6, 9, 12, and 15. A 6-percentage-point increase in expected score earns a reward of 0.006. On question 18, the environment subtracts all accumulated probe bonuses from the training post-test reward. For the same practice sequence and post-test draw, both variants therefore have the same undiscounted episode return as terminal-only Q-learning.

The optional `probe_score` callback on `TutoringEnv` provides the expected score. A replacement simulator needs this capability only for probe-reward training.

The probe is a privileged simulator training signal. Also, the existing streak comparison changes both reward and the state representation (`previous_correct` is included only for the streak learner). Unify the state representation before interpreting this as a reward-only ablation.

## Next experiments

1. Review the saved calibration and sensitivity results before changing assumptions; freeze the student model before final testing. Mathematical questions, the parameterized student, diagnostic logging, and the 18-question demo are integrated.
2. Compare the current history-based learner with a learner that sees only the practice step; add random practice as a simple final-evaluation baseline.
3. Log validation performance during training to choose a sufficient training budget. Evaluate multiple training seeds and all three practice budgets, then report the reserved test population.
4. Plot gains and seed variation, training progress, and skill/difficulty allocations. Write the ICML report and verify that its tables can be recovered from saved records.

## Historical demo results (previous configuration)

The following preserved results belong to the former two-skill, two-profile, 12-question demo. They are not results of the current three-skill, six-profile configuration and must not be reused as its evidence. No final results are claimed for the new configuration yet.

Mean gain in percentage points over training seeds 42–44. Each seed evaluated 250 matched episodes per profile using the 12-question practice budget.

| Policy | Algebra-support profile | Geometry-support profile | Mean gain | Difference vs terminal Q-learning |
| --- | ---: | ---: | ---: | ---: |
| Q-learning, terminal reward | 35.60 | 36.71 | 36.16 | 0.00 |
| Q-learning, streak reward | 38.35 | 36.53 | 37.44 | +1.29 |
| Q-learning, probe per question | 36.88 | 37.10 | 36.99 | +0.83 |
| Q-learning, probe per block | 37.88 | 37.45 | 37.67 | +1.51 |
| Fixed curriculum | 38.34 | 38.25 | 38.30 | +2.14 |
| Recent-accuracy heuristic | 35.59 | 34.10 | 34.84 | −1.32 |

The terminal-reward agent allocated 21.8% of algebra-support practice to easy algebra and 16.5% of geometry-support practice to the same action. It allocated 20.5% and 31.2%, respectively, to hard geometry. The fixed curriculum gave both profiles the same sequence. These results show that the learned policy's practice allocation varied with the student profile.

Against terminal-reward Q-learning, the block variant gained 2.07, 0.21, and 2.25 points across the three seeds. The question variant gained −0.02, 0.31, and 2.22 points. The fixed curriculum had the highest mean gain. These measurements apply to the two simulated profiles and the mock learning rule.
