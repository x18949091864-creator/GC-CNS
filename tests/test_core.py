import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from gc_cns import basis, composition, control_bases, auxiliary_loss, rms_loss
from gc_cns.atomref import fit_reference
from gc_cns.calibration import grad_norm
from gc_cns.calibration import anchoring, pooled_coefficients
from gc_cns.datasets import extract_targets, read_split
from gc_cns.evaluation import checkpoint_epoch, fixed_balance, paired_bootstrap, same_composition

def fraction_rows(rows):
    return np.stack([composition(row) for row in rows])

class CoreTest(unittest.TestCase):
    def setUp(self):
        self.c=fraction_rows([[1], [1,8], [8], [1,8]])
        self.q=basis(self.c)
        self.p=np.eye(4)-self.q@self.q.T

    def test_atomic_fractions(self):
        c=composition([8,8,1])
        np.testing.assert_allclose(c[[0,7]], [1/3,2/3])
        self.assertEqual(c.shape, (118,))

    def test_symmetry_and_idempotence(self):
        np.testing.assert_allclose(self.p.T,self.p,atol=1e-13)
        np.testing.assert_allclose(self.p@self.p,self.p,atol=1e-13)

    def test_retained_space_orthogonality(self):
        np.testing.assert_allclose(self.p@self.q,0,atol=1e-13)

    def test_element_shifts_float64(self):
        e=torch.tensor([.3,.5,-.1,.6],dtype=torch.float64)
        shift=self.c@np.arange(118)
        for loss in (auxiliary_loss,rms_loss):
            self.assertAlmostEqual(float(loss(e,e*0,self.q)),float(loss(e+torch.from_numpy(shift),e*0,self.q)),12)

    def test_same_composition_centering(self):
        e=torch.tensor([1.,-3.,5.],dtype=torch.float64)
        q=basis(fraction_rows([[1,8]]*3))
        torch.testing.assert_close(auxiliary_loss(e,e*0,q),(e-e.mean()).abs().mean())

    def test_full_rank_and_zero_residual_gradient(self):
        e=torch.tensor([1.,0.],requires_grad=True)
        for loss in (auxiliary_loss,rms_loss):
            aux=loss(e,e*0,basis(fraction_rows([[1],[8]])))
            self.assertEqual(float(aux.detach()),0)
            self.assertTrue(torch.equal(torch.autograd.grad(aux,e)[0],torch.zeros(2)))
        zero=torch.zeros(4,requires_grad=True)
        self.assertTrue(torch.equal(torch.autograd.grad(rms_loss(zero,zero*0,self.q),zero)[0],torch.zeros(4)))

    def test_near_rank_cutoff(self):
        for epsilon,rank in [(1e-12,1),(1e-8,2)]:
            c=np.array([[.5,.5],[.5+epsilon,.5-epsilon],[.5,.5]])
            self.assertEqual(basis(c).shape[1],rank)

    def test_truncation_only_numerically_annihilates_discarded_component(self):
        c=np.array([[.5,.5],[.5+1e-12,.5-1e-12],[.5,.5]])
        q=basis(c)
        remainder=np.linalg.norm(c-q@(q.T@c))
        self.assertGreater(remainder,0.)
        self.assertLess(remainder,2e-12)

    def test_permutation_equivariance(self):
        order=[2,0,3,1]
        e=torch.tensor([.3,.5,-.1,.6])
        for loss in (auxiliary_loss,rms_loss):
            torch.testing.assert_close(loss(e,e*0,self.q),loss(e[order],e*0,basis(self.c[order])))

    def test_autograd_orthogonality_and_gradcheck(self):
        e=torch.tensor([.3,.5,-.1,.6],dtype=torch.float64,requires_grad=True)
        for loss in (auxiliary_loss,rms_loss):
            func=lambda u:loss(u,torch.zeros_like(u),self.q)
            g,=torch.autograd.grad(func(e),e)
            np.testing.assert_allclose(self.q.T@g.numpy(),0,atol=1e-12)
            self.assertTrue(torch.autograd.gradcheck(func,(e,)))

    def test_random_rank_and_constant(self):
        _,r,_=control_bases(self.q,204,349)
        self.assertEqual(self.q.shape,r.shape)
        np.testing.assert_allclose(r.T@r,np.eye(r.shape[1]),atol=1e-13)
        np.testing.assert_allclose(r[:,0],np.ones(4)/2,atol=1e-13)

    def test_shuffle_matches_permuted_composition_space(self):
        s,_,perm=control_bases(self.q,204,349)
        q=basis(self.c[perm])
        np.testing.assert_allclose(s@s.T,q@q.T,atol=1e-13)

    def test_frozen_calibration_weights(self):
        base=Path(__file__).resolve().parents[1]/"configs"
        receipt=json.loads((base/"jarvis/formation_calibration.json").read_text(encoding="utf8"))
        squared, scales, weights=pooled_coefficients(receipt["batches"])
        self.assertEqual(receipt["lambda"],weights)
        self.assertEqual(receipt["squared_gradient_sums"],squared)
        alignn=json.loads((base/"alignn/formation_calibration.json").read_text(encoding="utf8"))
        out=anchoring(alignn["pooled_unweighted_RMS"], .25, .5)
        self.assertEqual(alignn["lambda"],out["lambda"])

    def test_calibration_is_a_scalar_and_keeps_reference_params(self):
        layer=torch.nn.Linear(1,1)
        before={k:v.clone() for k,v in layer.state_dict().items()}
        self.assertGreater(grad_norm(layer(torch.ones(2,1)).square().mean(),tuple(layer.parameters())),0)
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in layer.state_dict().items()))
        self.assertTrue(all(v.grad is None for v in layer.parameters()))

    def test_atomref_uses_fixed_train_fit(self):
        y=self.c@np.arange(118)+3
        coeff,rank=fit_reference(self.c,y)
        self.assertEqual(rank,2)
        np.testing.assert_allclose(self.c@coeff,y,atol=1e-12)
        self.assertEqual(np.count_nonzero(coeff),2)

    def test_bootstrap_and_earliest_best(self):
        b=paired_bootstrap(np.full((5,3),2.),np.full((5,3),1.),["b","b","a"])
        self.assertEqual(b["relative_ci95"],[50.,50.])
        self.assertEqual(checkpoint_epoch([2.,1.,1.]),1)

    def test_same_composition_and_fixed_balanced(self):
        y=np.array([1.,2.,3.]); p=np.array([2.,2.,4.])
        s=same_composition(y,p,["a","a","b"])
        self.assertEqual(s,{"pairs":1,"eligible":1,"mae":1.,"rmse":1.,"ranking_accuracy":0.})
        b=fixed_balance(p,y,[[.5,-1,.5]],fraction_rows([[1],[1,8],[8]]))
        self.assertEqual(b,{"mae":1.,"rmse":1.})

    def test_zip_identity_and_zero_targets(self):
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/"fixture.zip"
            with ZipFile(a,"w") as z:
                z.writestr("records.json",json.dumps([{"id":"test-a","gap pbe":0.},{"id":"test-b","gap pbe":1.}]))
            h=hashlib.sha256(a.read_bytes()).hexdigest()
            split=Path(tmp)/"identity.csv"
            split.write_text("raw_index,sample_id,split\n1,test-b,validation\n0,test-a,train\n")
            rows=read_split(split)
            self.assertEqual([r["target"] for r in extract_targets(a,"records.json","id","gap pbe",rows,h)],[1.,0.])
            rows[0]["sample_id"]="not-test-b"
            with self.assertRaises(ValueError):
                extract_targets(a,"records.json","id","gap pbe",rows,h)

if __name__=="__main__":
    unittest.main()
