"""Default fraction tutor. Inference from frozen response fits uses the standard library."""

import json
from pathlib import Path

from config import DIFFICULTIES, TOPICS
from substitution import SubstitutionPolicy

DEFAULT_POLICY = "Mastery (fixed 50/50)"
CHECKPOINT = "tutor_checkpoint.json"


class FixedPaceTutor:
    def __init__(self, topic_policy, tables):
        self.topic_policy = topic_policy
        self.start, self.correct, self.advance, slow_factor = tables
        self.rates = (slow_factor, 1.0)
        # Value of a latent level is its predicted accuracy averaged over difficulties.
        value = [sum(row)/len(DIFFICULTIES) for row in zip(*self.correct)]
        delta = [b-a for a,b in zip(value,value[1:])] + [0.0]
        self.benefits = [[p*v for p,v in zip(row,delta)] for row in self.advance]

    def reset(self):
        # Each pace retains three hypotheses about which topic was initially weakest.
        self.states = [[[(self.start[int(topic != weak)]).copy() for topic in TOPICS]
                        for weak in TOPICS] for _ in self.rates]
        self.weights = [[1/len(TOPICS)] * len(TOPICS) for _ in self.rates]
        self.previous = None

    def observe(self, skill, level, correct):
        likelihood = [p if correct else 1-p for p in self.correct[level]]
        for rate, states, weights in zip(self.rates,self.states,self.weights):
            for h, hypothesis in enumerate(states):
                # Infer pre-question mastery from the response, then advance it for practice.
                joint = [p*l for p,l in zip(hypothesis[skill],likelihood)]
                evidence = sum(joint)
                weights[h] *= evidence
                posterior = [v/evidence for v in joint]
                moved = [p*q*rate for p,q in zip(posterior,self.advance[level])]
                hypothesis[skill] = [p-out+inc for p,out,inc in zip(posterior,moved,[0.0]+moved[:-1])]
            total = sum(weights)
            weights[:] = [w/total for w in weights]

    def choose(self, obs):
        if obs.step == 0:
            self.reset()
        else:
            self.observe(*self.previous, obs.previous_correct)
        topic, _ = self.topic_policy.choose(obs)
        skill = TOPICS.index(topic)
        # Mix the two predicted benefits equally, preserving both conditional mastery estimates.
        self.gains = [0.0]*len(DIFFICULTIES)
        for rate, states, weights in zip(self.rates,self.states,self.weights):
            belief = [sum(w*p for w,p in zip(weights,probs))
                      for probs in zip(*(h[skill] for h in states))]
            for level, benefits in enumerate(self.benefits):
                self.gains[level] += 0.5 * rate * sum(p*g for p,g in zip(belief,benefits))
        level = max(range(len(self.gains)), key=self.gains.__getitem__)
        self.previous = skill, level
        return topic, DIFFICULTIES[level]


def default_tutor(budget):
    """Load the frozen seed-42 fit. Student seeds do not select model weights."""
    data = json.loads(Path(__file__).with_name(CHECKPOINT).read_text(encoding="utf-8"))
    horizon = min(map(int,data["topic_fits"]), key=lambda n: (abs(n-budget),n))
    trained = data["topic_fits"][str(horizon)]
    # Match relative progress for custom budgets; supported study horizons use their exact steps.
    indices = [t*horizon//budget for t in range(budget)]
    selector = SubstitutionPolicy(tuple(map(tuple,data["actions"])),
                                  [tuple(trained["schedule"][i]) for i in indices],
                                  [trained["weights"][i] for i in indices], True)
    selector.threshold = trained["threshold"]
    tracker_horizon = min(map(int,data["mastery_fits"]), key=lambda n: (abs(n-budget),n))
    return FixedPaceTutor(selector, data["mastery_fits"][str(tracker_horizon)])
