"""Infer latent learning pace online from answers and compare matched tutoring gains."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from config import DIFFICULTIES, TOPICS
from question_bank import FractionQuestionBank
from response_mastery import ResponseTutor, fit, practice_data
from student import StudentSimulator
from substitution import SubstitutionPolicy, matched_students
from tutoring import TutoringEnv


class InferredPaceTutor:
    """Maintain two conditional mastery filters and a posterior over their learning rates."""
    def __init__(self, topic_policy, fitted, update_pace=True):
        self.topic_policy = topic_policy
        self.filters = [ResponseTutor(None, hypothesis, fitted) for hypothesis in ("slow", "fast")]
        self.update_pace = update_pace
        self.reset()

    def reset(self):
        self.pace_prob = np.array([0.5, 0.5])  # Balanced prior from the experimental design.
        for model in self.filters:
            model.reset()
        self.previous = None

    def observe(self, skill, level, hit):
        # Score the answer under each pace before either filter learns from it.
        probs = np.array([model.belief(skill) @ model.correct[level] for model in self.filters])
        if self.update_pace:
            self.pace_prob *= probs if hit else 1 - probs
            self.pace_prob /= self.pace_prob.sum()
        for model in self.filters:
            model.observe(skill, level, hit)

    def choose(self, obs):
        if obs.step == 0:
            self.reset()
        else:
            self.observe(*self.previous, obs.previous_correct)
        topic, _ = self.topic_policy.choose(obs)
        skill = TOPICS.index(topic)
        # Average expected progress across the joint pace/mastery belief.
        gains = sum(p * model.factor * (model.benefits @ model.belief(skill))
                    for p, model in zip(self.pace_prob, self.filters))
        level = int(gains.argmax())
        self.previous = skill, level
        return topic, DIFFICULTIES[level]


def compare(budget, root, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads((root/f"substitution-{budget}"/"config.json").read_text())
    previous = root/f"response-mastery-{budget}"
    labeled = json.loads((previous/"models.json").read_text())
    with (previous/"episodes.csv").open() as f:
        reference = list(csv.DictReader(f))
    bank = FractionQuestionBank(base["seed"])
    forms = {k: bank.assessment(f"substitution-{k}",1 if k=="training" else 12)
             for k in ("pre","training","validation","test")}
    metric_names = ("gain_pp","sampled_pp","vs_blind","vs_disclosed","vs_direct","hard")
    blocks = defaultdict(list)
    fitted = {}
    diag = defaultdict(lambda: np.zeros(4))
    with (output/"episodes.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["training_seed","student_seed","weak_skill","pace","policy",*metric_names,"actions"])
        for seed_text, fits in base["fits"].items():
            seed = int(seed_text)
            # No student pace labels enter training, validation, or policy selection.
            train = practice_data("train",seed,600,budget,disclose_pace=False)
            validation = practice_data("validation",seed,144,budget,disclose_pace=False)
            fitted[seed] = fit(train,validation,static=False)
            selector = SubstitutionPolicy(bank.actions,list(map(tuple,base["schedule"])),fits["history"]["weights"],True)
            selector.threshold = fits["history"]["threshold"]
            for row in reference:
                if int(row["training_seed"]) != seed:
                    continue
                ss, weak, pace = int(row["student_seed"]), row["weak_skill"], row["pace"]
                params = matched_students(ss,"test")[weak,pace]
                disclosed = float(row["gain_pp"])
                blind = disclosed - float(row["vs_blind"])
                direct = disclosed - float(row["vs_direct"])
                for arm, model in (("latent", fitted[seed]), ("fixed_prior", fitted[seed]),
                                   ("labeled_fit", labeled[seed_text]["dynamic"])):
                    tutor = InferredPaceTutor(selector, model, update_pace=arm!="fixed_prior")
                    student = StudentSimulator(params)
                    env = TutoringEnv(student,bank,forms["pre"],forms["test"],budget,record_steps=False)
                    obs = env.reset(ss)
                    pre = student.expected_score(forms["pre"])
                    actions = []
                    hard = 0
                    for step in range(budget+1):
                        if step < budget:
                            action = tutor.choose(obs)
                        else:
                            # Include the final answer in the end-of-episode inference diagnostic.
                            tutor.observe(*tutor.previous, obs.previous_correct)
                        prob = tutor.pace_prob[1]
                        label = float(pace=="fast")  # Evaluation diagnostic only.
                        acc = 0.5 if abs(prob-0.5)<1e-12 else float((prob>0.5)==bool(label))
                        diag[arm,step,pace] += (1,prob,acc,(prob-label)**2)
                        if step < budget:
                            obs, _, _ = env.step(action)
                            actions.append(bank.actions.index(action))
                            hard += action[1]=="hard"
                    gain = 100*(student.expected_score(forms["test"])-pre)
                    metrics = (gain,100*(env.post_score-env.pre_score),gain-blind,gain-disclosed,gain-direct,hard)
                    writer.writerow([seed,ss,weak,pace,arm,*metrics," ".join(map(str,actions))])
                    blocks[arm,pace,ss].append(metrics)
            print(f"Budget {budget}, completed seed {seed}",flush=True)
    (output/"models.json").write_text(json.dumps(fitted,indent=2))
    with (output/"pace_inference.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy","answers_seen","pace","episodes","mean_p_fast","accuracy","brier"])
        for key,(n,pr,ac,br) in sorted(diag.items()):
            writer.writerow([*key,int(n),pr/n,ac/n,br/n])
    with (output/"summary.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy","pace","metric","mean","cohort_se"])
        for arm in ("latent","fixed_prior","labeled_fit"):
            for pace in ("slow","fast"):
                values = [list(map(mean,zip(*rows)))+[mean(r[0] for r in rows)-
                          mean(r[0] for r in blocks["fixed_prior",p,ss])]
                          for (a,p,ss),rows in blocks.items() if (a,p)==(arm,pace)]
                for metric,v in zip((*metric_names,"vs_fixed_prior"),zip(*values)):
                    writer.writerow([arm,pace,metric,mean(v),stdev(v)/len(v)**0.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget",required=True,type=int,choices=(18,27))
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--output-dir",required=True,type=Path)
    args = parser.parse_args()
    compare(args.practice_budget,args.results,args.output_dir)
