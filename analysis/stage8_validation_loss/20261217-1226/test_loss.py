import unittest
import torch
import numpy as np
from audit import valid,sums,reference_median,condition,learner
from analyze import classify,cutoff,groups,design
from causal_intervention import UpdateProbe

class Tests(unittest.TestCase):
    def test_identity_and_gradient(self):
        source=torch.ones(1,2,3,4,requires_grad=True)
        grads=[]
        for mode in ['detach_target','replace']:
            out=UpdateProbe(1,mode,[0,2]).intervene(source)
            self.assertTrue(torch.equal(source,out))
            grads.append(torch.autograd.grad(out.sum(),source)[0])
        self.assertTrue(torch.equal(*grads))
        self.assertEqual(grads[0][:,:,1].sum(),0)

    def test_missing(self):
        self.assertIsNone(reference_median(torch.ones(1,1,1,1),[0],0)[1])

    def test_mask(self):
        x=torch.tensor([[[1],[1],[1],[0]]])
        m=valid(x,torch.tensor([[[0],[1],[0],[0]]]))
        self.assertEqual(m.flatten().tolist(),[1,1,0,0])
        self.assertEqual(sums(x*2,x*0,m),(4.,2))

    def test_signed(self):
        x=torch.ones(1,1,1)
        loss=lambda v:sums(x*v,x*0,x)[0]
        self.assertEqual(loss(2)-loss(1),1.5)
        self.assertEqual(loss(1)-loss(2),-1.5)

    def test_order(self):
        q=torch.arange(24.).reshape(1,2,3,4)
        def run(order):
            return {m:UpdateProbe(0,m,[1,2]).intervene(q).tolist() for m in order}
        modes=['detach_target','replace']
        self.assertEqual(run(modes),run(reversed(modes)))

    def test_override_restoration(self):
        old=learner.NQLearner.train
        with condition(0):
            self.assertIsNot(old,learner.NQLearner.train)
        self.assertIs(old,learner.NQLearner.train)
        for g in range(1,4):
            with condition(g):
                self.assertEqual(learner.POISON_RADIUS_C,.5*g)
        self.assertEqual(learner.POISON_RADIUS_C,1.5)

    def test_ties(self):
        z=np.array([.2,.5,.5,.9])
        self.assertEqual(sum(z>cutoff(z,2)),1)
        self.assertEqual(cutoff(z,4),-np.inf)

    def test_fallback(self):
        sel=np.array([True,True]+[False]*18)
        base=np.zeros(20,bool)
        base[2]=True
        p,_,r=classify(np.arange(20),sel,base,np.ones(20,bool),1)
        self.assertEqual(r,0)
        self.assertTrue(np.array_equal(p,base))

    def test_folds(self):
        test=[]
        for f in design['folds']:
            self.assertEqual(len(set(sum(f.values(),[]))),16)
            test.extend(f['test'])
        self.assertEqual(len(set(test)),16)

    def test_features(self):
        for cols in groups.values():
            self.assertFalse(set(cols)&{'agent','seed','g','label','changed','attack','rejected','clean'})

if __name__=='__main__':
    unittest.main()
