# Personalized Learning System

Experiment runs write to the local `results/` directory. Result paths below refer to those generated files. The default tutor loads the included `tutor_checkpoint.json`.

A three-person project for a 6000-level introductory reinforcement learning course. We test whether a tutoring policy gives students with different needs different practice sequences, and whether those sequences improve learning under the same question budget.

The main experiment candidate is **three fraction skills, three difficulty levels, and 18 practice questions**. Budget comparisons use 9, 18, and 27 questions. Six population groups cross the weakest skill with slow/fast learning; each group contains sampled individuals with different initial mastery and learning rates. The simulator is explicit and reproducible, and its assumptions are assessed separately from RL effectiveness.

## Main experiment results

The default tutor uses practice answers to update skill mastery under a fixed 50/50 mixture of slow and fast learning rates. We evaluated its frozen seed-42 checkpoint against a fixed curriculum, a recent-accuracy heuristic, and tabular Q-learning trained separately for each budget. Q-learning received the terminal post-test reward and trained for 15,000 episodes per seed (42–46). All policies took the same pretest and post-test on matched simulated students. The test cohort contained 750 slow and 750 fast learners, equally divided among the three initially weak skills. We reused that cohort across budgets and training seeds.

Mean **sampled post-test minus pretest gain**, in percentage points. The last two columns are paired differences computed before rounding. The default and fixed policies use the same schedule for a given student across training seeds.

| Questions | Students | Default tutor | Q-learning | Fixed curriculum | Recent accuracy | Default minus Q-learning | Default minus fixed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | Slow | 14.92 | 10.89 | 12.40 | 13.52 | +4.03 | +2.52 |
| 18 | Slow | 25.65 | 16.59 | 21.04 | 20.51 | +9.06 | +4.62 |
| 27 | Slow | 31.25 | 21.43 | 26.19 | 23.98 | +9.83 | +5.07 |
| 9 | Fast | 25.41 | 18.52 | 25.28 | 20.87 | +6.89 | +0.14 |
| 18 | Fast | 34.53 | 25.51 | 31.58 | 26.95 | +9.02 | +2.95 |
| 27 | Fast | 37.15 | 29.24 | 34.28 | 28.95 | +7.91 | +2.87 |

**Slow learners.** The default tutor’s lead grew at each budget against both baselines. Most of the increase came between 9 and 18 questions. Extending practice from 18 to 27 added a further 0.77 points to its lead over Q-learning and 0.45 to its lead over the fixed curriculum.

**Fast learners.** At 9 questions the default and fixed curriculum were effectively tied (paired difference +0.14 points, approximate 95% interval −0.17 to +0.44). The default’s lead over fixed rose to about three points at 18 and held there at 27. Its lead over Q-learning peaked at 18 and narrowed by 1.12 points at 27, even as the default tutor’s own gain rose to 37.15 points. The default beat Q-learning for both pace groups in every training seed at every budget.

The interval averages paired differences across training seeds for each student and estimates cohort uncertainty within each weak-skill group, conditional on the five fitted Q-learners. All three replay audits passed across 90,000 evaluation episodes. Profile-level scores, episode records, and audits are saved for [9 questions](results/main-final-9/summary.csv), [18 questions](results/main-final-18/summary.csv), and [27 questions](results/main-final-27/summary.csv).

## Tutor policy design for the final system

**Use each answer to update estimated mastery for each skill. Choose the next question’s difficulty by how much practicing it is expected to improve performance on future questions.** The tutor can do this from the first question while it is still uncertain about the student’s learning pace.

We first tested whether matching a practice sequence to a student mattered. Giving a student the schedule of someone with a different weak skill cost 4.95, 4.18, and 3.55 percentage points at budgets of 9, 18, and 27 questions. Swapping schedules between slow and fast students with identical starting mastery cost 0.27, 0.56, and 0.42 points. This motivated a separate test of how pace should affect difficulty once the tutor has chosen a skill. [Schedule-swap experiment](#comparison-across-practice-budgets)

Mean expected post-test minus pretest gain, in percentage points, on the same 600 simulated test students across five training seeds. The blind tutor uses recent answers without a pace label. The mastery trackers share its topic selector so the comparison isolates the difficulty rule.

| Difficulty policy | 18 questions, slow | 18 questions, fast | 27 questions, slow | 27 questions, fast |
| --- | ---: | ---: | ---: | ---: |
| Blind tutor | 25.03 | 33.14 | 30.78 | 36.54 |
| Pace disclosed directly to the tutoring policy | 23.68 | 34.02 | 29.63 | 37.20 |
| Mastery updated with simulator equations and disclosed pace | 26.75 | 34.92 | 31.84 | 37.42 |
| Mastery learned from answers, pace disclosed | 26.08 | 34.76 | 31.50 | 37.28 |
| Mastery learned from answers, pace inferred | 25.65 | 34.61 | 31.46 | 37.27 |
| Mastery learned from answers, pace weights held at 50/50 | 25.61 | 34.62 | 31.46 | 37.28 |

Direct disclosure helped fast students at both budgets, but it made the tutor give slow students too little hard practice on skills they already knew. At 18 questions, hard practice on their two stronger skills fell from 4.64 to 2.50 questions. The response-trained tracker recovered the loss even with pace hidden. Slow students gained 0.63 points over blind at 18 questions and 0.67 at 27. [Practice breakdown](results/pace-trajectory-breakdown.csv) · [18-question results](results/inferred-pace-18/summary.csv) · [27-question results](results/inferred-pace-27/summary.csv)

**Final design.** Keep an estimate of mastery under each plausible learning rate and average the predicted benefit of easy, medium, and hard practice across those estimates. A fixed 50/50 mixture is a practical starting point. Updating the pace probabilities changed the chosen difficulty on only 1.19% of identical-history decisions at 18 questions and 0.92% at 27. The system can therefore personalize practice without asking students to identify their pace or waiting to classify them. These results support that design in the fraction simulator. Its effects on human learners remain untested. [Decision replay](results/pace-decision-overlap.csv) · [Policy implementation](inferred_pace.py)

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
| `tutor_policy.py`, `tutor_checkpoint.json` | Default tutor and frozen weights for topic selection and fixed 50/50 mastery tracking. |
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

**Default tutor.** Run `python -B demo.py` for an 18-question validation session. Before generating each question, the demo prints the topic selected from practice history, the predicted improvement in future correctness on that topic for easy, medium, and hard practice, and the difficulty with the largest benefit. After each response, both the slow and fast mastery estimates update. Their mixture weights stay at 50/50. The profile shown in the demo configures the simulated student and is hidden from the tutor. Use `--policy fixed` or `--policy recent` for the earlier demos.

The demo and `experiment.py` load the same seed-42 checkpoint with standard-library Python. The experiment reports the default tutor first and uses it as the reference for paired gains. Q-learning and the existing baselines remain comparison policies. The checkpoint includes the 9-, 18- and 27-question substitution topic selectors and the 18- and 27-question response-trained mastery fits. A 9-question session uses the 18-question mastery fit. For a custom budget, the loader chooses the nearest fit for each component and maps topic-selection steps by relative session progress. The checkpoint stays fixed across evaluation seeds.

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
3. Log validation performance during training to choose a sufficient training budget. The five-seed test comparison at all three budgets is reported above.
4. Plot gains and seed variation, training progress, and skill/difficulty allocations. Write the ICML report and verify that its tables can be recovered from saved records.

## Historical demo results (previous configuration)

The following preserved results belong to the former two-skill, two-profile, 12-question demo. They are not results of the current three-skill, six-profile configuration and must not be reused as its evidence. See [Main experiment results](#main-experiment-results) for the current system.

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

## One-question substitution experiment

Run `python -B substitution.py` for the 18-question comparison. The command creates a fresh result directory. The saved [summary](results/substitution-18/summary.csv), [individual gains and schedules](results/substitution-18/episodes.csv), and [model weights and validation scores](results/substitution-18/config.json) reproduce the first run.

At each training prefix, the simulator tries all nine actions from the same hidden state and finishes each branch with the original fixed suffix. The target for each action is its expected final score minus the scheduled action's expected final score. Each step has a separate ridge regression using recent answers and last difficulty per skill (answer counts capped at three). The step-only model estimates the mean of the same labels. Both reconsider the next question after every step. Training prefixes use an equal mixture of fixed and random actions. Each policy selects its substitution threshold on validation students using complete episodes.

Five seeds (42–46) each trained on 600 episodes and selected a threshold on 24 matched validation sextets. Test evaluation used the same 100 held-out sextets for each seed. A sextet rotates one sampled three-skill mastery vector across weak skills and crosses it with two learning rates. Each recipient is reset and receives its opposite-pace partner's schedule or each of its two same-pace, different-weak-skill partners' schedules. The pace swap holds initial mastery fixed. The skill swap holds learning rate and the set of starting mastery values fixed. The two strong-skill values rotate along with the weak one. Practice answer draws are matched by seed. Item text does not affect this simulator within a skill/difficulty pair.

| Policy | Expected gain (pp) | Loss from weak-skill swap (pp) | Loss from pace swap (pp) |
| --- | ---: | ---: | ---: |
| Fixed | 26.22 | 0.00 | 0.00 |
| Step only | 28.63 | 0.00 | 0.00 |
| History | 29.08 | 4.18 | 0.56 |

History improved expected gain over step only by 0.46 points (range 0.23–0.69 across training seeds). The two swap losses are separate comparisons against the history policy's own schedule. Summary standard errors describe variability across matched test sextets after averaging over the five fitted seeds. Episode scores are fractions. The two skill donor columns follow configured topic order with the recipient's weak topic omitted. The action sequence uses zero-based indices into `config.json`'s action list.

### Comparison across practice budgets

Use `python -B substitution.py --practice-budget 9` or `--practice-budget 27` to train each horizon separately. The default remains 18. Each run used the same five training seeds, 600 training episodes per seed, validation threshold grid, and 600 held-out test students. Training labels use the remaining fixed schedule for the selected horizon. Results below use expected assessment gains in percentage points.

| Practice questions | Fixed gain | Step-only gain | History gain | History minus step only | Weak-skill swap loss | Pace swap loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [9](results/substitution-9/summary.csv) | 18.76 | 18.76 | 20.50 | +1.74 | 4.95 | 0.27 |
| [18](results/substitution-18/summary.csv) | 26.22 | 28.63 | 29.08 | +0.46 | 4.18 | 0.56 |
| [27](results/substitution-27/summary.csv) | 30.18 | 32.88 | 33.66 | +0.78 | 3.55 | 0.42 |

All five seeds showed a decreasing weak-skill swap loss and the largest pace swap loss at 18 questions. From 9 to 27 questions the weak-skill swap loss fell by 1.40 points (approximate paired 95% interval for the decrease, 0.96 to 1.84). Pace swap loss rose by 0.28 points from 9 to 18 (0.19 to 0.38), then fell by 0.14 points from 18 to 27 (0.07 to 0.21). These intervals use the standard error across 100 matched test sextets after averaging each sextet's paired difference across the five fitted seeds.

At 9 questions every step-only policy retained the fixed schedule. At 27, history's gain over step only ranged from −0.14 to +1.74 points across training seeds. Each swap loss compares two uses of the same history policy's schedules. The history-minus-step-only column compares the two separately fitted policies.

### Pace disclosure

Run `python -B pace_reveal.py --practice-budget 9 --output-dir results/my-pace-9` in a fresh output directory. Set the budget to 18 or 27 for the other horizons. The experiment uses the one-question substitution policy. All arms train on the same 600 episodes per seed. Five training seeds use the original matched validation and test cohorts. Each disclosed decision uses the public history features, the binary slow/fast label, and their interactions. The weak skill, exact rate, and mastery remain hidden. The no-reveal validation threshold is shared by all arms. Delayed disclosure begins at question 7 and preserves the six-question no-reveal prefix exactly.

| Questions | Expected gain, never / after 6 / start (pp) | Pace swap loss, never / after 6 / start (pp) |
| ---: | ---: | ---: |
| [9](results/pace-reveal-9/summary.csv) | 20.50 / 20.63 / 20.46 | 0.27 / 0.82 / 1.11 |
| [18](results/pace-reveal-18/summary.csv) | 29.08 / 28.76 / 28.85 | 0.56 / 1.29 / 1.59 |
| [27](results/pace-reveal-27/summary.csv) | 33.66 / 33.33 / 33.42 | 0.42 / 0.63 / 1.02 |

The largest schedule mismatch cost occurs at 18 questions under every disclosure condition. With immediate disclosure, the 18-question swap loss exceeded the losses at 9 and 27 by 0.48 and 0.56 points. An auxiliary ridge classifier trained on public features predicted pace on no-reveal test trajectories with 52–54% accuracy after six answers (balanced chance 50%). Early inference was difficult for this readout, yet immediate disclosure did not improve mean scores. These measurements concern a fitted tutor with a fixed switching threshold. Each result directory includes matched episode gains, schedules, per-step inference accuracy counts, and standard errors conditional on the fitted training seeds.

### Mastery-based difficulty with known pace

Run `python -B mastery_tutor.py --practice-budget 18 --output-dir results/my-mastery-18` in a fresh directory. Use 27 for the longer budget. The experiment reads the saved substitution fits and pace-reveal trajectories under `results/`. It compares all policies on the same 600 matched test students and five fitted topic selectors.

The blind policy chooses the topic from the current answer history. A three-hypothesis Bayesian filter starts with equal prior probability for each possible weak skill and midpoint values from the simulator's population ranges. A response updates the hypothesis probabilities using pre-question mastery. The known slow/fast category sets the growth-rate midpoint used to advance mastery after each practice question. The filter receives only practice actions and correctness plus the disclosed category. For the chosen topic, the tutor selects the difficulty with the largest posterior expected immediate mastery gain. The shared growth-rate factor cancels in this ranking. The pooled-rate control uses one common update rate. The guarded variant also requires at least 70% posterior probability that hard is the best difficulty before assigning it. This cutoff was fixed before evaluating the variants.

| Budget and group | Blind gain | Direct pace reveal | Mastery-based gain | Mastery minus blind |
| --- | ---: | ---: | ---: | ---: |
| [18, slow](results/mastery-18/summary.csv) | 25.03 | 23.68 | 26.75 | +1.72 |
| 18, fast | 33.14 | 34.02 | 34.92 | +1.77 |
| [27, slow](results/mastery-27/summary.csv) | 30.78 | 29.63 | 31.84 | +1.05 |
| 27, fast | 36.54 | 37.20 | 37.42 | +0.88 |

Values are expected assessment gains in percentage points. For slow learners, using their pace in the mastery update added 0.63 points at 18 questions and 0.20 at 27 over the identical pooled-rate tracker. Premature hard questions (hard chosen while a lower difficulty would have produced greater immediate growth at true mastery) fell from 2.83 to 0.79 per episode at 18 and from 3.04 to 0.86 at 27. The guard further reduced those counts to 0.65 and 0.72, at costs of 0.04 and 0.02 expected points. Assigning hard on every step produced slow-group gains of 14.60 and 23.98. The mastery tracker uses the known response and learning equations of this simulator. Hidden individual mastery is used only for evaluation.

### Learning mastery transitions from practice responses

Run `python -B response_mastery.py --practice-budget 18 --output-dir results/my-response-18` from an environment with NumPy and PyTorch. Use 27 for the longer budget. The reference runs used Python 3.10, NumPy 2.2.6 and PyTorch 2.5.1 on CPU. The runner reads the previously fitted topic selectors and the matched baseline results from the substitution and mastery experiments.

The filter tracks four ordered latent levels per topic. At each step it predicts the answer, updates its beliefs with the observed correctness, and applies a learned probability of advancing one level given the practiced difficulty and current level. A fitted shared multiplier scales that probability for the disclosed slow pace. The model marginalizes which topic initially needs support. For the topic selected by the frozen blind tutor, it chooses the difficulty with the largest expected improvement in future correctness averaged over easy, medium and hard questions.

Each budget and training seed uses 600 training students with balanced topic exposure and independently randomized difficulties. The loss is the negative log likelihood of the binary answers. Model selection uses the same loss on 144 independent validation students. No true mastery values, individual learning rates, weak-skill labels, simulator equations, post-tests or privileged rollout targets enter fitting the new filter. The shared topic selector comes from the earlier simulation-trained policy. The test uses the same 100 matched sextets and five training seeds as the previous comparisons.

| Budget and group | Direct reveal gain | Blind gain | Response-trained gain | Known-equation tracker gain |
| --- | ---: | ---: | ---: | ---: |
| [18, slow](results/response-mastery-18/summary.csv) | 23.68 | 25.03 | 26.08 | 26.75 |
| 18, fast | 34.02 | 33.14 | 34.76 | 34.92 |
| [27, slow](results/response-mastery-27/summary.csv) | 29.63 | 30.78 | 31.50 | 31.84 |
| 27, fast | 37.20 | 36.54 | 37.28 | 37.42 |

Values are mean expected assessment gains in percentage points. For slow students, the response-trained policy exceeded blind across all five seeds, by 0.72–1.46 points at 18 and 0.51–0.86 at 27. The fitted update also reduced slow-group next-answer log loss against a separately fitted static latent-level control on the same held-out trajectories (0.655 vs 0.714 at 18 and 0.655 vs 0.739 at 27). This evaluates the model's predictions and teaching choices. Its latent levels have no direct observed mastery labels. Each result directory contains the fitted tables and validation losses, matched episode schedules and scores, and paired cohort standard errors.

### Inferring pace from practice answers

Run `python -B inferred_pace.py --practice-budget 18 --output-dir results/my-inferred-18`, or use 27 for the longer budget. The NumPy/PyTorch environment and saved comparison fits are the same as in the response-mastery experiment. Each seed uses the same randomized practice actions and responses as its disclosed-pace fit. The new likelihood marginalizes a single hidden pace for each entire learner trajectory during training and validation. The online filter starts with an equal mixture of two learning rates and updates their probabilities from the likelihood of each new answer. It ranks difficulties by posterior expected progress, retaining uncertainty about both pace and current mastery. The design assumes two ordered rates with equal population proportions. No individual pace labels enter the latent fit or its decisions. The existing blind topic selector remains fixed.

| Budget and group | Blind gain | Inferred-pace gain | Disclosed-pace gain |
| --- | ---: | ---: | ---: |
| [18, slow](results/inferred-pace-18/summary.csv) | 25.03 | 25.65 | 26.08 |
| 18, fast | 33.14 | 34.61 | 34.76 |
| [27, slow](results/inferred-pace-27/summary.csv) | 30.78 | 31.46 | 31.50 |
| 27, fast | 36.54 | 37.27 | 37.28 |

Values are mean expected assessment gains in percentage points across the same 600 held-out students and five training seeds. The slow-group paired gain over blind was +0.63 at 18 (four of five seeds) and +0.67 at 27 (five of five). Pace classification accuracy rose from 50% at reset to 77.4% after 18 answers and 78.3% after 27. These last readings include the final answer. Allowing the pace probabilities to update added 0.044 and −0.004 slow-group points over a fixed 50/50 mixture that still updated both conditional mastery estimates. Each output directory contains the fitted latent tables, paired episodes, cohort standard errors and per-question pace diagnostics. The optional comparison arm labeled_fit infers pace online using the earlier pace-labeled training fits.
