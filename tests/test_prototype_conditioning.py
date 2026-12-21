"""PatchDN conditioning tests using synthetic CPU tensors and no pretrained weights."""

import unittest

import torch

from models.denoise_models.PatchDN import PatchDN
from runner import build_parser


def small_args(*options):
    return build_parser().parse_args([
        '--use_pretraining_condition', '--enc_in', '3', '--pred_len', '8',
        '--patch_size', '4', '--stride', '2', '--d_model_d', '8', '--n_heads_d', '2',
        *options,
    ])


class PrototypeConditioningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.residual = torch.randn(2, 8, 3)
        self.t = torch.tensor([2, 7])
        self.center = torch.randn(2, 8, 3)

    def conditions(self, model, center):
        # The output head starts at zero, so inspect the actual modulation inputs.
        seen = []

        def capture(module, inputs):
            seen.append(inputs[1].detach().clone())

        layers = [*model.blocks, model.final_layer]
        handles = [layer.register_forward_pre_hook(capture) for layer in layers]
        try:
            output = model(self.residual, self.t, center)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(output.shape, self.residual.shape)
        self.assertEqual(len(seen), len(layers))
        for condition in seen[1:]:
            torch.testing.assert_close(condition, seen[0], rtol=0, atol=0)
        return seen[0].reshape(2, 3, -1)

    def test_default_uses_only_time_and_one_shared_prototype(self):
        model = PatchDN(small_args()).eval()
        self.assertEqual(model.condition_prototype_fusion, 'prototype_only')
        self.assertEqual(model.condition_prototype_num, 40)
        actual = self.conditions(model, self.center)
        weights = model.last_condition_prototype_weights
        self.assertEqual(weights.shape, (2, 40))
        selected = model.condition_prototypes[weights.argmax(-1)]
        time = model.t_embedder(self.t.repeat_interleave(3)).reshape(2, 3, -1)
        torch.testing.assert_close(actual, time + selected[:, None, :], rtol=0, atol=0)

    def test_fixed_assignment_removes_direct_center_dependence(self):
        model = PatchDN(small_args('--condition_prototype_num', '1')).eval()
        first = self.conditions(model, self.center)
        second = self.conditions(model, -self.center)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_legacy_and_disabled_prototypes(self):
        for count in (4, 0):
            with self.subTest(count=count):
                args = small_args('--condition_prototype_num', str(count),
                                  '--condition_prototype_fusion', 'additive')
                model = PatchDN(args).eval()
                actual = self.conditions(model, self.center)
                term = model.y_embedder(self.center.transpose(1, 2).reshape(6, 8)).reshape(2, 3, 8)
                if count:
                    shared = model.last_condition_prototype_weights @ model.condition_prototypes
                    term = term + shared[:, None, :]
                time = model.t_embedder(self.t.repeat_interleave(3)).reshape(2, 3, -1)
                torch.testing.assert_close(actual, time + term, rtol=0, atol=0)

    def test_weighted_per_variable_prototypes(self):
        args = small_args('--condition_prototype_scope', 'per_variable',
                          '--condition_prototype_mode', 'weighted')
        model = PatchDN(args).eval()
        actual = model._apply_condition_prototypes(torch.randn(2, 3, 8))
        weights = model.last_condition_prototype_weights
        expected = torch.einsum('bnk,nkd->bnd', weights, model.condition_prototypes)
        torch.testing.assert_close(actual, expected)

    def test_hard_assignment_keeps_projector_gradients(self):
        model = PatchDN(small_args()).train()
        embedding = torch.randn(2, 3, 8, requires_grad=True)
        condition = model._apply_condition_prototypes(embedding)
        (condition * torch.randn_like(condition)).sum().backward()
        for tensor in (embedding, model.condition_prototypes,
                       model.condition_prototype_projector[0].weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
