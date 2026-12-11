"""Fit a pace-aware latent mastery update by maximizing practice-response likelihood."""

import argparse
import csv
import json
from collections import defaultdict
from math import log
from pathlib import Path
from random import Random
from statistics import mean, stdev

import numpy as np
import torch

from config import DIFFICULTIES, TOPICS
from mocks import PROFILE_METADATA
from question_bank import FractionQuestionBank
from student import StudentSimulator
from substitution import SubstitutionPolicy, matched_students
from tutoring import Question, TutoringEnv


def practice_data(split, seed, students, budget, *, disclose_pace=True):
    """Generate randomized practice. Only difficulty, binary response and pace enter fitting."""
    rng = Random(f"response-data:{split}:{seed}")
    levels = np.empty((students, len(TOPICS), budget // len(TOPICS)), dtype=np.int64)
    answers = np.empty_like(levels, dtype=bool)
    fast = []
    for i in range(students):
        profile = rng.choice(tuple(PROFILE_METADATA))
        student = StudentSimulator(profile, split=split)
        student.reset(rng.randrange(2**32))
        if disclose_pace:
            fast.append(PROFILE_METADATA[profile]["pace"] == "fast")
        for visit in range(levels.shape[2]):
            for skill, topic in enumerate(TOPICS):
                d = rng.randrange(len(DIFFICULTIES))
                levels[i,skill,visit] = d
                answers[i,skill,visit] = student.answer(Question("practice",topic,DIFFICULTIES[d])).correct
    observations = (levels, answers, fast) if disclose_pace else (levels, answers)
    return tuple(torch.as_tensor(v) for v in observations)


class ResponseModel(torch.nn.Module):
    """Four ordered latent levels; practice can advance one level or leave it unchanged."""
    def __init__(self, static=False):
        super().__init__()
        self.static = static
        # Generic initial values; both latent starting distributions and all emissions are fitted.
        self.start_logits = torch.nn.Parameter(torch.tensor([[2.,1.,0.,-1.], [-1.,0.,1.,2.]]))
        self.response_logits = torch.nn.Parameter(torch.tensor([[-2.,-1.,1.,2.]] * 3))
        self.advance_logits = torch.nn.Parameter(torch.zeros(3,3))
        self.pace_logit = torch.nn.Parameter(torch.tensor(0.0))

    def probabilities(self):
        start = self.start_logits.softmax(dim=1)
        correct = self.response_logits.sort(dim=1).values.sigmoid()
        advance = torch.nn.functional.pad(self.advance_logits.sigmoid(), (0,1))
        if self.static:
            advance = advance * 0
        return start, correct, advance, self.pace_logit.sigmoid()

    def sequence_loglik(self, levels, answers, fast):
        # Filter each skill under two possible starting priors. Marginalize which skill was weak.
        n, skills, visits = levels.shape
        start, correct, advance, slow_factor = self.probabilities()
        state = start.expand(n*skills,-1,-1)
        evidence = torch.zeros(n*skills,2)
        factor = torch.where(fast, 1., slow_factor).repeat_interleave(skills)[:,None]
        for t in range(visits):
            d = levels[:,:,t].reshape(-1)
            hit = answers[:,:,t].reshape(-1,1)
            likelihood = torch.where(hit, correct[d], 1-correct[d])
            weighted = state * likelihood[:,None,:]
            total = weighted.sum(dim=2)
            evidence = evidence + total.log()
            state = weighted / total[:,:,None]
            moved = state * (advance[d]*factor)[:,None,:]
            state = state - moved + torch.nn.functional.pad(moved[:,:,:-1], (1,0))
        weak, strong = evidence.reshape(n,skills,2).unbind(dim=2)
        log_likelihood = torch.logsumexp(strong.sum(1,keepdim=True)+weak-strong, dim=1)-log(skills)
        return log_likelihood

    def forward(self, levels, answers, fast=None):
        if fast is None:
            # Each learner retains one unobserved pace for the entire sequence.
            count = len(levels)
            hypotheses = torch.arange(2).bool().repeat_interleave(count)
            conditional = self.sequence_loglik(levels.repeat(2,1,1), answers.repeat(2,1,1), hypotheses)
            log_likelihood = conditional.reshape(2,count).logsumexp(dim=0) - log(2)
        else:
            log_likelihood = self.sequence_loglik(levels, answers, fast)
        return -log_likelihood.mean()/levels[0].numel()


def fit(train, validation, static):
    model = ResponseModel(static)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    best_loss, saved = float("inf"), None
    for epoch in range(1,101):
        optimizer.zero_grad()
        loss = model(*train)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                validation_loss = model(*validation).item()
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    saved = dict(epoch=epoch, validation_nll=best_loss,
                                 tables=[x.tolist() for x in model.probabilities()])
    return saved


class ResponseTutor:
    def __init__(self, topic_policy, pace, fit_result):
        self.topic_policy = topic_policy
        self.start, self.correct, self.advance, slow_factor = map(np.asarray, fit_result["tables"])
        self.factor = 1.0 if pace == "fast" else float(slow_factor)
        # Score improvement is the change in predicted success on balanced future questions.
        value = self.correct.mean(axis=0)
        self.benefits = self.advance * np.diff(value, append=value[-1])
        self.reset()

    def reset(self):
        # Hypothesis h says skill h starts from the lower prior. Its identity is hidden.
        self.state = np.tile(self.start[1], (3,3,1))
        self.state[np.arange(3),np.arange(3)] = self.start[0]
        self.weights = np.full(3,1/3)
        self.previous = None

    def belief(self, skill):
        return self.weights @ self.state[:,skill,:]

    def observe(self, skill, level, hit):
        likelihood = self.correct[level] if hit else 1-self.correct[level]
        weighted = self.state[:,skill,:] * likelihood
        mass = weighted.sum(axis=1)
        self.weights *= mass
        self.weights /= self.weights.sum()
        state = weighted / mass[:,None]
        moved = state * self.advance[level] * self.factor
        self.state[:,skill,:] = state - moved
        self.state[:,skill,1:] += moved[:,:-1]

    def choose(self, obs):
        if obs.step == 0:
            self.reset()
        else:
            self.observe(*self.previous, obs.previous_correct)
        topic, _ = self.topic_policy.choose(obs)
        skill = TOPICS.index(topic)
        # Pace scales every candidate's progress equally and drops out of the ranking.
        level = int((self.benefits @ self.belief(skill)).argmax())
        self.previous = skill, level
        return topic, DIFFICULTIES[level]


def compare(budget, root, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads((root/f"substitution-{budget}"/"config.json").read_text())
    reference = defaultdict(dict)
    with (root/f"mastery-{budget}"/"episodes.csv").open() as f:
        for row in csv.DictReader(f):
            if row["policy"] in ("blind","direct_reveal","mastery"):
                key = int(row["training_seed"]), int(row["student_seed"]), row["weak_skill"], row["pace"]
                reference[key][row["policy"]] = float(row["gain_pp"])
    bank = FractionQuestionBank(base["seed"])
    forms = {k: bank.assessment(f"substitution-{k}",1 if k=="training" else 12)
             for k in ("pre","training","validation","test")}
    saved = {}
    cells = defaultdict(list)
    with (output/"episodes.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["training_seed","student_seed","weak_skill","pace","gain_pp","sampled_pp","hard",
                         "vs_blind","vs_direct","vs_tracker","nll","static_nll","actions"])
        for seed_text, fits in base["fits"].items():
            seed = int(seed_text)
            train = practice_data("train",seed,600,budget)
            validation = practice_data("validation",seed,144,budget)
            dynamic, static = [fit(train,validation,s) for s in (False, True)]
            saved[seed] = dict(dynamic=dynamic,static=static)
            selector = SubstitutionPolicy(bank.actions,list(map(tuple,base["schedule"])),fits["history"]["weights"],True)
            selector.threshold = fits["history"]["threshold"]
            for key, ref in reference.items():
                training_seed, student_seed, weak, pace = key
                if training_seed != seed:
                    continue
                # Only the evaluation environment may inspect student parameters or expected scores.
                params = matched_students(student_seed,"test")[weak,pace]
                student = StudentSimulator(params)
                env = TutoringEnv(student,bank,forms["pre"],forms["test"],budget,record_steps=False)
                obs = env.reset(student_seed)
                pre = student.expected_score(forms["pre"])
                tutor = ResponseTutor(selector,pace,dynamic)
                diagnostic = ResponseTutor(selector,pace,static)
                path, losses, hard = [], np.zeros(2), 0
                for _ in range(budget):
                    action = tutor.choose(obs)
                    skill, level = tutor.previous
                    probs = np.array([m.belief(skill) @ m.correct[level] for m in (tutor,diagnostic)])
                    obs, _, _ = env.step(action)
                    losses -= np.log(probs if obs.previous_correct else 1-probs)
                    diagnostic.observe(skill,level,obs.previous_correct)
                    path.append(bank.actions.index(action))
                    hard += action[1]=="hard"
                gain = 100*(student.expected_score(forms["test"])-pre)
                sampled = 100*(env.post_score-env.pre_score)
                vals = (gain,sampled,hard,gain-ref["blind"],gain-ref["direct_reveal"],gain-ref["mastery"],*(losses/budget))
                writer.writerow([*key,*vals," ".join(map(str,path))])
                cells[pace,student_seed].append(vals)
            print(f"Budget {budget}, finished seed {seed}",flush=True)
    (output/"models.json").write_text(json.dumps(saved,indent=2))
    with (output/"summary.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pace","metric","mean","cohort_se"])
        for pace in ("slow","fast"):
            blocks = [list(map(mean,zip(*rows))) for (p,_),rows in cells.items() if p==pace]
            for metric,values in zip(("gain_pp","sampled_pp","hard","vs_blind","vs_direct","vs_tracker","nll","static_nll"),zip(*blocks)):
                writer.writerow([pace,metric,mean(values),stdev(values)/len(values)**0.5])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-budget",type=int,required=True,choices=(18,27))
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    compare(args.practice_budget,args.results,args.output_dir)
