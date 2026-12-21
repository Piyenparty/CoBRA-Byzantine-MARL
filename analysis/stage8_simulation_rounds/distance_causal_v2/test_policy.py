import json
from pathlib import Path
import unittest
import numpy as np
from policy import reason, relative_distance, strict_cut

class TestDecision(unittest.TestCase):
    def setUp(self):
        self.rule={'distance_cut':1.55,'fusion_cut':.2}

    def test_rank_one_can_use_distance_with_negative_delta(self):
        self.assertEqual(reason(1,1.6,.01,-.01,self.rule),'distance')
        self.assertEqual(reason(2,1.6,.01,-.01,self.rule),'keep')

    def test_fusion_requires_both_strict_conditions(self):
        self.assertEqual(reason(2,1.,.3,.01,self.rule),'counterfactual')
        for p,d in [(0.2,1.),(.3,0.),(.1,1.),(.3,-.1)]:
            self.assertEqual(reason(2,1.,p,d,self.rule),'keep')
        self.assertEqual(reason(1,1.55,.2,0.,self.rule),'keep')

    def test_distance_is_round_local(self):
        scores=relative_distance([1]*8+[0]*8).reshape(2,8)
        np.testing.assert_allclose(scores[0],1)
        np.testing.assert_array_equal(scores[1],0)
        with self.assertRaises(ValueError):
            relative_distance([np.nan]*8)

    def test_budget_ties_and_empty(self):
        self.assertEqual(strict_cut([.8,.8,.4],1,1.),.8)
        self.assertEqual(strict_cut([],0,1.),1.)
        self.assertEqual(strict_cut([.1],0,1.),.1)

    def test_nonfinite_evidence_cannot_trigger_a_decision(self):
        with self.assertRaises(ValueError):
            reason(1,2.,.9,np.nan,self.rule)

if __name__=='__main__':
    unittest.main()
