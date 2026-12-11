"""Verify the batch likelihood against the deployed, response-only filtering update."""

import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("torch"),
                     "The response mastery experiment requires NumPy and PyTorch.")
class ResponseFilterTests(unittest.TestCase):
    def test_prediction_precedes_update_and_matches_training(self):
        import numpy as np
        import torch
        from response_mastery import ResponseModel, ResponseTutor

        model = ResponseModel()
        fit = {"tables": [x.detach().tolist() for x in model.probabilities()]}
        levels = torch.tensor([[[0,2],[2,1],[1,0]], [[1,0],[0,2],[2,1]]])
        answers = torch.tensor([[[1,0],[0,0],[1,1]], [[0,1],[1,1],[0,1]]], dtype=torch.bool)
        expected = model(levels,answers,torch.tensor([False,True])).item()
        loss = 0.
        for i,pace in enumerate(("slow","fast")):
            tutor = ResponseTutor(None,pace,fit)
            for t in range(2):
                for skill in range(3):
                    d, hit = int(levels[i,skill,t]), bool(answers[i,skill,t])
                    prob = tutor.belief(skill) @ tutor.correct[d]
                    loss -= math.log(prob if hit else 1-prob)
                    tutor.observe(skill,d,hit)
                    np.testing.assert_allclose(tutor.state.sum(axis=2), 1, atol=1e-6)
            self.assertAlmostEqual(tutor.weights.sum(),1)
        self.assertAlmostEqual(loss / levels.numel(), expected, places=6)

    def test_pace_enters_only_after_practice(self):
        import numpy as np
        from response_mastery import ResponseModel, ResponseTutor

        fit = {"tables": [x.detach().tolist() for x in ResponseModel().probabilities()]}
        slow, fast = [ResponseTutor(None,p,fit) for p in ("slow","fast")]
        np.testing.assert_array_equal(slow.belief(0), fast.belief(0))
        np.testing.assert_array_equal(slow.benefits, fast.benefits)
        for tutor in (slow, fast):
            tutor.observe(0,1,True)
        np.testing.assert_array_equal(slow.weights,fast.weights)
        self.assertGreater(fast.belief(0) @ np.arange(4), slow.belief(0) @ np.arange(4))
        np.testing.assert_array_equal(slow.state[:,1,:],fast.state[:,1,:])

    def test_hidden_pace_marginal_likelihood_matches_online_filter(self):
        import numpy as np
        import torch
        from inferred_pace import InferredPaceTutor
        from response_mastery import ResponseModel, practice_data

        # Removing labels preserves the exact practice sequences used by the labeled fit.
        data = practice_data("train",42,8,18,disclose_pace=False)
        labeled = practice_data("train",42,8,18)
        self.assertEqual(len(data),2)
        for hidden, known in zip(data,labeled):
            self.assertTrue(torch.equal(hidden,known))
        levels, answers = data
        model = ResponseModel()
        result = {"tables":[v.detach().tolist() for v in model.probabilities()]}
        expected = model(*data).item()
        loss = 0.
        for i in range(len(levels)):
            tutor = InferredPaceTutor(None,result)
            step = 0
            for t in range(levels.shape[-1]):
                for skill in range(3):
                    d, hit = int(levels[i,skill,t]), bool(answers[i,skill,t])
                    like = np.array([m.belief(skill) @ m.correct[d] for m in tutor.filters])
                    if not hit:
                        like = 1-like
                    predicted = tutor.pace_prob @ like
                    posterior = tutor.pace_prob * like / predicted
                    loss -= math.log(predicted)
                    tutor.observe(skill,d,hit)
                    np.testing.assert_allclose(tutor.pace_prob,posterior)
                    if step == 0:
                        np.testing.assert_allclose(tutor.pace_prob,[0.5,0.5])
                    step += 1
            tutor.reset()
            np.testing.assert_equal(tutor.pace_prob,[0.5,0.5])
        self.assertAlmostEqual(loss/levels.numel(),expected,places=6)
