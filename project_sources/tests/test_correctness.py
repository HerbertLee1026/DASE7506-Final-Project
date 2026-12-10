import ast
import math
import unittest
import zipfile
from typing import Optional

import torch
from torch.nn import functional as F

from opd.data import answer, through_eos, split_ids
from opd.loss import aligned, objective, pack
from opd.record import ROOT, sha


class Correctness(unittest.TestCase):
    def test_kl_direction_gradient_and_freeze(self):
        s = torch.tensor([[1.2, -0.2, 0.7]],requires_grad=True)
        t = torch.tensor([[0.1, 2., -0.5]],requires_grad=True)
        labels = torch.tensor([2])
        loss, _, _ = objective(s,t,labels,"reverse_kl")
        p, q = s.detach().softmax(-1), t.detach().softmax(-1)
        ratios = (p/q).log()
        expected = (p*ratios).sum()
        self.assertAlmostEqual(loss.item(),expected.item(),places=6)
        self.assertGreater(abs(expected.item()-(q*(q/p).log()).sum().item()),0.01)
        loss.backward()
        torch.testing.assert_close(s.grad,p*(ratios-expected))
        self.assertIsNone(t.grad)
        for col in range(3):
            delta=torch.zeros_like(s)
            delta[0,col]=1e-3
            diff=(objective(s+delta,t,labels,"reverse_kl")[0]-objective(s-delta,t,labels,"reverse_kl")[0])/.002
            self.assertAlmostEqual(diff.item(),s.grad[0,col].item(),places=3)
        equal=objective(s,s,labels,"reverse_kl")[0]
        self.assertAlmostEqual(equal.item(),0.,places=6)

    def test_alignment_mask_and_eos_equals_pad(self):
        completion=[through_eos([6,9,9],[9]), through_eos([4,5,6],[9])]
        ids, attention, valid=pack([[1,2,3],[7]],completion,9,"cpu")
        self.assertEqual(ids[:,1:][valid[:,1:]].tolist(),[6,9,4,5,6])
        self.assertEqual(attention.tolist(),[[1]*5,[1,1,1,1,0]])
        logits=torch.arange(10.).reshape(2,5,1).requires_grad_()
        chosen=aligned(logits,valid)
        self.assertEqual(chosen.flatten().tolist(),[2,3,5,6,7])
        chosen.sum().backward()
        self.assertEqual(logits.grad.flatten().tolist(),[0,0,1,1,0,1,1,1,0,0])

    def test_extraction_and_split(self):
        for bad in ["42","#### 4,2","#### 1\nthen 3","#### 1/2",""]:
            self.assertIsNone(answer(bad))
        self.assertEqual(answer("work\n#### -1,200.50"),answer("#### -1200.5"))
        ids=split_ids(7473,43127)
        self.assertEqual(ids,split_ids(7473,43127))
        self.assertFalse(set(ids["validation"]) & set(ids["train"]))

    def test_trl_static_loss_and_gradient(self):
        wheel=ROOT / ".cache/wheels/trl-0.17.0-py3-none-any.whl"
        if not wheel.exists():
            self.skipTest("TRL reference wheel unavailable")
        with zipfile.ZipFile(wheel) as archive:
            tree=ast.parse(archive.read("trl/trainer/gkd_trainer.py"))
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="generalized_jsd_loss")
        fn.decorator_list=[]
        scope={"torch":torch,"F":F,"Optional":Optional}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(wheel),"exec"),scope)
        torch.manual_seed(123)
        s=torch.randn(2,5,7,requires_grad=True)
        t=torch.randn_like(s)
        labels=torch.tensor([[1,-100,2,-100,1],[-100,1,2,3,4]])
        valid=labels!=-100
        ref=scope[fn.name](s,t,labels=labels,beta=1.,temperature=1.)
        ours=objective(s[valid],t[valid],labels[valid],"reverse_kl")[0]
        torch.testing.assert_close(ref,ours)
        torch.testing.assert_close(torch.autograd.grad(ref,s)[0],torch.autograd.grad(ours,s)[0])
        print("TRL 0.17.0 isolated original method",sha(wheel),"abs_error",abs((ours-ref).item()))
