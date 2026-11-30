import unittest

import torch

from train_twopairs import ZeroingRMSprop


class TrainingWrapperTests(unittest.TestCase):
    def test_optimizer_clears_gradient_after_each_step(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = ZeroingRMSprop([parameter], lr=0.01)
        completed_updates = []
        optimizer._after_update = completed_updates.append
        (parameter.square().sum()).backward()
        self.assertIsNotNone(parameter.grad)
        optimizer.step()
        if parameter.grad is not None:
            self.assertTrue(torch.equal(parameter.grad, torch.zeros_like(parameter.grad)))
        self.assertEqual(completed_updates, [1])


if __name__ == "__main__":
    unittest.main()
