
import unittest

import torch
from torch import nn

from neural_network import (
    target_function,
    create_dataset,
    build_model,
    build_training_components,
    train_model,
    evaluate_model,
    count_parameters,
)


class TestNeuralNetwork(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        torch.manual_seed(42)

        (
            cls.x_train,
            cls.y_train,
            cls.x_test,
            cls.y_test,
        ) = create_dataset()

        cls.model = build_model()

        cls.initial_parameters = [
            p.detach().clone()
            for p in cls.model.parameters()
        ]

        cls.before = evaluate_model(
            cls.model, cls.x_test, cls.y_test
        )

        cls.history = train_model(
            cls.model,
            cls.x_train,
            cls.y_train,
        )

        cls.after = evaluate_model(
            cls.model, cls.x_test, cls.y_test
        )

    def test_dataset_shapes(self):

        self.assertEqual(
            tuple(self.x_train.shape), (200, 1)
        )

        self.assertEqual(
            tuple(self.y_train.shape), (200, 1)
        )

        self.assertEqual(
            tuple(self.x_test.shape), (199, 1)
        )

        self.assertEqual(
            tuple(self.y_test.shape), (199, 1)
        )

    def test_independent_test_inputs(self):

        overlap = torch.isin(
            self.x_test.flatten(),
            self.x_train.flatten(),
        )

        self.assertFalse(overlap.any().item())

    def test_target_function(self):

        x = torch.tensor([
            [-2.0], [-0.5], [0.0], [0.5], [2.0]
        ])

        expected = torch.tensor([
            [-1.5], [-1.0], [0.0], [1.0], [1.5]
        ])

        torch.testing.assert_close(
            target_function(x), expected
        )

    def test_model_output_shape(self):

        model = build_model()

        with torch.no_grad():
            output = model(self.x_train)

        self.assertEqual(
            tuple(output.shape), (200, 1)
        )

    def test_parameter_count(self):

        self.assertEqual(
            count_parameters(self.model), 321
        )

    def test_training_components(self):

        criterion, optimizer = build_training_components(
            build_model()
        )

        self.assertIsInstance(criterion, nn.MSELoss)

        self.assertIsInstance(
            optimizer, torch.optim.Adam
        )

    def test_training_history_length(self):

        self.assertEqual(len(self.history), 500)

    def test_parameters_updated(self):

        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(
                self.initial_parameters,
                self.model.parameters(),
            )
        )

        self.assertTrue(changed)

    def test_loss_decreases(self):

        self.assertLess(
            self.history[-1],
            self.history[0] * 0.1,
        )

    def test_test_mse_improves(self):

        self.assertLess(
            self.after["mse"],
            self.before["mse"],
        )

        self.assertLess(self.after["mse"], 0.01)

    def test_finite_results(self):

        self.assertTrue(
            torch.isfinite(
                torch.tensor(self.history)
            ).all().item()
        )

        self.assertTrue(
            torch.isfinite(
                self.after["prediction"]
            ).all().item()
        )

    def test_training_reproducibility(self):

        torch.manual_seed(42)

        model = build_model()

        history = train_model(
            model,
            self.x_train,
            self.y_train,
        )

        result = evaluate_model(
            model, self.x_test, self.y_test
        )

        torch.testing.assert_close(
            torch.tensor(history),
            torch.tensor(self.history),
            rtol=1e-5,
            atol=1e-7,
        )

        torch.testing.assert_close(
            result["prediction"],
            self.after["prediction"],
            rtol=1e-5,
            atol=1e-7,
        )


if __name__ == "__main__":
    unittest.main()
