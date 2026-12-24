"""Small deterministic tests of mixed objectives and portability contracts."""
import unittest
import torch
from tools.gpu.model import Backbone, loss_components, resolve_device, wdl_from_cp
from tools.gpu.common import F

class PipelineTests(unittest.TestCase):
    def test_probabilities_and_all_objectives(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        y = wdl_from_cp(torch.tensor([-2000., -100., 0., 100., 2000.]))
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y.sum(1), torch.ones(5))
        torch.testing.assert_close(y[:, 0], y.flip(0)[:, 2])
        model = Backbone(32)
        # Two labelled static positions and one 2-candidate ranking group,
        # 2 active IDs per king perspective; real game/teacher labels exercise
        # objectives absent from incomplete smoke games.
        ids = torch.tensor([1, F+2, 3, F+4] * 4)
        offsets = torch.arange(0, 17, 2)
        pred = model(ids, offsets, torch.tensor([24, 12, 0, 8]),
                     torch.tensor([0., 100., 50., -50.]))
        batch = dict(static=torch.tensor([True, True, False, False]),
                     cp=torch.tensor([20., -90., 50., 100.]),
                     wdl=torch.tensor([[.4,.5,.1],[-1.,-1.,-1.],[-1.,-1.,-1.],[-1.,-1.,-1.]]),
                     outcome=torch.tensor([1.,0.,float('nan'),float('nan')]),
                     sign=torch.tensor([1,1,1,-1]), pair_i=torch.tensor([2]),
                     pair_j=torch.tensor([3]), pair_gap=torch.tensor([80.]),
                     pair_weight=torch.tensor([1.]))
        terms, counts = loss_components(pred, batch)
        self.assertEqual(counts, dict(static=2,teacher_wdl=1,outcomes=2,pairs=1))
        self.assertTrue(all(v.item()>0 and v.isfinite() for v in terms.values()))
        sum(terms.values()).backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
        self.assertGreater(model.bucket.weight.grad.abs().sum().item(),0)
        self.assertGreater(model.shared.weight.grad.abs().sum().item(),0)

    def test_cpu_device_and_unavailable_accelerators(self):
        self.assertEqual(resolve_device('cpu','auto'), (torch.device('cpu'),'fp32'))
        with self.assertRaises(ValueError): resolve_device('cpu','fp16')
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError): resolve_device('cuda','auto')
            with self.assertRaises(RuntimeError): resolve_device('rocm','auto')
        if not (hasattr(torch,'xpu') and torch.xpu.is_available()):
            with self.assertRaises(RuntimeError):resolve_device('xpu','auto')

if __name__=='__main__':unittest.main()
