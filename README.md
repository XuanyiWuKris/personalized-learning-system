# Personalized Learning System

A three-person project for a 6000-level introductory reinforcement learning course. We test whether a tutoring policy gives students with different needs different practice sequences, and whether those sequences improve learning under the same question budget.

## Workspace layout

| File | Responsibility |
| --- | --- |
| `tutoring.py` | Shared question and response types, plugin interfaces, observations, episode budget, and reward. |
| `mocks.py` | Mock question bank, two student profiles, practice learning dynamics, and assessment scoring. |
| `policies.py` | Tabular Q-learning, a fixed curriculum, and a recent-accuracy heuristic. |
| `experiment.py` | Command-line entry point for training, matched evaluation, and reporting. |
| `requirements.txt` | Runtime requirements. The project uses Python 3.10+ and its standard library. |

The student simulator handles answers and learning. The prompt generator supplies questions within the exam scope. The outer loop passes the policy's choice to the generator, passes the resulting question to the simulator, and returns the next observation and reward.

## Run the experiment

Use a local Conda environment with Python 3.10 or later. The reference runs used the local Miniconda `base` interpreter with Python 3.13.12. There are no packages to install.

```powershell
conda activate base
python -B experiment.py
python -B experiment.py --shape-reward
python -B experiment.py --compare-probe-rewards
python -B experiment.py --practice-budget 8 --episodes 3000 --evaluation-students 100 --runs 2
```

If Conda is installed in your Windows home directory and its command is unavailable in PowerShell, invoke that environment's interpreter directly.

```powershell
& "$env:USERPROFILE\miniconda3\python.exe" -B experiment.py
```

The defaults are 12 practice questions per student, 15,000 training episodes per seed, and 250 evaluation students per profile per seed. The three training seeds start at 42. Use `--help` for the full list of options.

## Integrate the student simulator and prompt generator

Create a `TutoringEnv(student, generator, pretest, posttest, practice_budget)` for each student configuration. Training and final evaluation should use distinct post-test forms. The environment uses the following contracts, which are implemented by the mocks.

| Component | Contract |
| --- | --- |
| Student simulator | `reset(seed)` restores the initial student state and initializes the practice random stream. `answer(question)` returns `Response(correct=...)` and applies any practice learning. `assess(questions, seed)` returns a score in `[0, 1]` without changing familiarity, practice RNG, or other student state. |
| Prompt generator | `actions` lists the available `(topic, difficulty)` pairs with each topic's difficulty labels in increasing order. `reset(seed)` starts a new episode, and `get_question(topic, difficulty)` returns a matching `Question`. |
| Question | `id`, `topic`, and `difficulty` are string fields. `text` is optional when only symbolic items are needed. |
| Environment | `reset(seed)` returns the first observation. `step(action)` returns `(observation, reward, done)`. The budget and final reward are controlled here. |

The environment and policies derive their action spaces from the generator. The mock exam uses algebra and geometry with easy, medium, and hard questions. To use a different topic or difficulty count with the mocks, pass your labels to `MockQuestionBank` and provide corresponding mastery and learning-rate values and difficulty labels to `MockStudent`. The experiment entry point wires up the default mocks.

The evaluation loop needs a policy with a `choose(observation)` method. To try another learning algorithm, implement that method and supply its training routine in place of the Q-learning routine in `experiment.py`. The environment and baselines can be reused.

## Experiment design

- **Students.** One profile starts weaker in algebra and the other starts weaker in geometry. In each profile, the weaker topic starts at mastery 0.22 with a learning rate of 0.36. The stronger topic starts at 0.66 with a learning rate of 0.14. The simulator samples practice answers from a logistic function of mastery and difficulty. It assumes feedback on every practice question and awards the greatest learning update for questions slightly above current mastery.
- **Observations.** The policy receives practice history and the number of questions already used. Q-learning uses the latest difficulty and correctness for each topic. The shaped-reward version also tracks whether the preceding answer was correct. The assessment scores, profile label, learning rate, and simulator mastery are absent from the observation.
- **Policies.** Q-learning uses epsilon-greedy exploration, a learning rate of 0.10, and an undiscounted return. Its exploration rate decays from 1.00 to 0.05. The fixed curriculum interleaves topics and cycles through difficulties. The adaptive heuristic tries each topic, prioritizes the topic with the lowest accuracy over its last three attempts, and adjusts that topic's difficulty up after a correct answer or down after an incorrect one.
- **Reward.** By default, practice reward is zero until the final step, which returns the training post-test score. With `--shape-reward`, every correct practice answer earns 0.02, and every correct answer that immediately follows another correct answer also incurs a 0.03 penalty. The terminal step still includes the post-test score. The streak penalty applies across topics.
- **Assessment.** The pretest, training post-test, and final evaluation post-test have separate item IDs and the same coverage, with 12 items per topic and difficulty pair. Mock items within a pair have the same response probability. Assessments sample answers with independent randomness and leave the student unchanged. Evaluation uses the same forms, profile, question budget, and seeds for all policies within each comparison. The report shows post-test minus pretest scores and practice shares by profile.

## Expected-score probe rewards

The comparison command trains two additional Q-learning policies with identical observations and training budgets. The mock simulator estimates the expected score by averaging its correctness probabilities over a fixed set of training probes, with one item per topic and difficulty pair. This estimate leaves the student and its random state untouched. The probe items are separate from the pretest and both post-test forms.

- **Probe per question.** At each nonterminal checkpoint, score immediately before and after that question to credit only its gain.
- **Probe per block.** Score at reset and after each nonterminal checkpoint. Compare each reading with the previous checkpoint to credit the full block's gain.

The defaults are `--probe-interval 3` and `--probe-scale 0.10`. With a 12-question budget, bonuses occur on questions 3, 6, and 9. A 6-percentage-point increase in expected score earns a reward of 0.006. On question 12, the environment subtracts all accumulated probe bonuses from the training post-test reward. For the same practice sequence and post-test draw, both variants therefore have the same undiscounted episode return as terminal-only Q-learning.

The optional `probe_score` callback on `TutoringEnv` provides the expected score. A replacement simulator needs this capability only for probe-reward training.

## Held-out results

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
