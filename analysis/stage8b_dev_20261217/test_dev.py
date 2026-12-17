import unittest
import numpy as np
from classify_dev import threshold,metrics,paired
from causal_stage8 import build_plans

class DevelopmentTests(unittest.TestCase):
    def test_ties_and_small_samples(self):
        for a in [.01,.05,.10]:
            for x in [np.arange(28),np.ones(28),np.arange(28)//3]:
                self.assertLessEqual((x>threshold(x,a)).mean(),a)
    def test_denominators(self):
        y=np.arange(8)==4
        m=metrics(y,np.arange(8)<1)
        self.assertEqual((m['fn'],m['tp'],m['tn'],m['fp']),(1,0,6,1))
        self.assertAlmostEqual(m['fpr'],1/7)
    def test_pair(self):
        self.assertEqual(paired('x',np.zeros(16))['ties'],16)
    def test_all_subsets_with_ties(self):
        for bits in range(256):
            ids=[i for i in range(8) if bits>>i&1]
            e=dict(seed=127,submission_id='unit',agents=[
                dict(target_agent_id=i,reference_status='available',mean_q_vector_l2=3-i//2)
                for i in range(8)],audit_plan=dict(candidate_ids=ids,eligible_ids=ids,rankings={'B':ids}))
            p=build_plans(e)['plans']
            self.assertEqual(p['S1']['ranking'][:1],p['S2_e1']['ranking'][:1])
            self.assertEqual(p['S1']['ranking'][:2],p['S2_e2']['ranking'][:2])
if __name__=='__main__': unittest.main()
