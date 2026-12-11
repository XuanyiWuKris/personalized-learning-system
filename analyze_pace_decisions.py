"""Distinguish direct difficulty switches on one history from differences between deployed paths."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from config import DIFFICULTIES, TOPICS
from inferred_pace import InferredPaceTutor
from student import StudentSimulator
from substitution import matched_students
from tutoring import Question


def analyze(budget, root):
    folder = root / f"inferred-pace-{budget}"
    fits = json.loads((folder/"models.json").read_text())
    actions = json.loads((root/f"substitution-{budget}"/"config.json").read_text())["actions"]
    items = [Question(str(i),*a) for i,a in enumerate(actions)]
    pairs = defaultdict(dict)
    with (folder/"episodes.csv").open() as f:
        for row in csv.DictReader(f):
            if row["policy"] in ("latent","fixed_prior"):
                key = (row["training_seed"],int(row["student_seed"]),row["weak_skill"],row["pace"])
                pairs[key][row["policy"]] = row

    steps = defaultdict(Counter)
    first_steps = defaultdict(list)
    effects = defaultdict(list)
    flips = defaultdict(Counter)
    params = {}
    for (seed, ss, weak, pace), pair in pairs.items():
        latent, fixed = [list(map(int,pair[name]["actions"].split())) for name in ("latent","fixed_prior")]
        assert len(latent)==len(fixed)==budget
        if ss not in params:
            params[ss] = matched_students(ss,"test")
        student = StudentSimulator(params[ss][weak,pace])
        student.reset(ss)
        tutor = InferredPaceTutor(None, fits[seed])
        first = None
        for i,(a,b) in enumerate(zip(latent,fixed),1):
            q = items[a]
            sk = TOPICS.index(q.topic)
            # Replay on the latent path. Only pace weights vary in this comparison.
            slow,fast = [m.factor * (m.benefits @ m.belief(sk)) for m in tutor.filters]
            mixed = tutor.pace_prob[0]*slow + tutor.pace_prob[1]*fast
            equal = 0.5*slow + 0.5*fast
            choice, alternative = int(mixed.argmax()), int(equal.argmax())
            assert DIFFICULTIES[choice]==q.difficulty
            flip = choice!=alternative
            if first is None:
                assert items[b].topic==q.topic and items[b].difficulty==DIFFICULTIES[alternative]
                if flip:
                    first=i
            stats = steps[pace,i]
            stats["n"] += 1
            stats["same_history_flip"] += flip
            stats["pure_agree"] += int(slow.argmax()==fast.argmax())
            stats["raw_different_level"] += q.difficulty!=items[b].difficulty
            stats["raw_different_topic"] += q.topic!=items[b].topic
            stats["raw_different_action"] += a!=b
            stats["first"] += int(first==i)
            stats["abs_p_shift"] += abs(tutor.pace_prob[1]-0.5)
            stats["correct_class"] += (0.5 if abs(tutor.pace_prob[1]-0.5)<1e-12 else
                                       float((tutor.pace_prob[1]>0.5)==(pace=="fast")))
            if flip:
                flips[pace][DIFFICULTIES[alternative]+"->"+DIFFICULTIES[choice]]+=1
                stats["flip_gain_margin"] += mixed[choice]-mixed[alternative]
            tutor.observe(sk,choice,student.answer(q).correct)

        effect = float(pair["latent"]["gain_pp"])-float(pair["fixed_prior"]["gain_pp"])
        if first is None:
            assert abs(effect)<1e-9
        else:
            first_steps[pace].append(first)
        effects[pace].append((first,effect))
    assert len(pairs)==3000
    return steps,first_steps,effects,flips


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.open("x",newline="") as f:
        writer=None
        for budget in (18,27):
            steps,firsts,effects,flips=analyze(budget,args.results)
            for (pace,i),c in sorted(steps.items()):
                row=dict(budget=budget,pace=pace,question=i,**c)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row)+([] if "flip_gain_margin" in row else ["flip_gain_margin"]))
                    writer.writeheader()
                writer.writerow(row)
            for pace in ("slow","fast"):
                keys=[c for (p,_),c in steps.items() if p==pace]
                total=sum(keys,Counter())
                delta=[d for first,d in effects[pace] if first]
                print(budget,pace,"total",dict(total),"first_n",len(delta),"median first",median(firsts[pace]),"switches",dict(flips[pace]))
                print("changed gains",mean(delta),"positive",sum(d>1e-9 for d in delta),"negative",sum(d< -1e-9 for d in delta),"absolute",mean(map(abs,delta)))
