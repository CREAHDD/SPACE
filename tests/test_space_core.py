import unittest

import torch

from models.vit_space import SPACEKVAttention


class SPACECoreTest(unittest.TestCase):
    def test_zero_update_and_dense_merge(self):
        torch.manual_seed(7)
        module = SPACEKVAttention(
            dim=8,
            num_heads=2,
            qkv_bias=True,
            attn_drop=0.0,
            proj_drop=0.0,
            pair_budget=2,
        )
        module.initialize_fixed_basis()
        original = module._weight_slice("k").detach().clone()
        self.assertTrue(torch.allclose(module.adapted_weight("k"), original, atol=2e-6))

        module.select_pair_support(torch.randn_like(module.qkv.weight), "k", "gradient_topk")
        with torch.no_grad():
            module.k_log_scale[0] = 0.1
            module.k_left_coefficients[0] = 0.05
        adapted = module.adapted_weight("k").detach().clone()
        self.assertFalse(torch.allclose(adapted, original))

        module.merge_task_update()
        self.assertTrue(torch.allclose(module._weight_slice("k"), adapted, atol=2e-6))
        self.assertEqual(int(torch.count_nonzero(module.k_log_scale)), 0)
        self.assertEqual(module.k_pair_support.numel(), 0)
        self.assertTrue(torch.allclose(module.adapted_weight("k"), adapted, atol=2e-6))

    def test_forward_shape_and_random_support(self):
        torch.manual_seed(11)
        module = SPACEKVAttention(
            dim=8,
            num_heads=2,
            qkv_bias=True,
            attn_drop=0.0,
            proj_drop=0.0,
            pair_budget=3,
        )
        module.initialize_fixed_basis()
        module.select_pair_support(torch.randn_like(module.qkv.weight), "v", "random")
        self.assertEqual(tuple(module.v_pair_support.shape), (3, 2))
        inputs = torch.randn(2, 5, 8)
        self.assertEqual(tuple(module(inputs).shape), tuple(inputs.shape))


if __name__ == "__main__":
    unittest.main()
