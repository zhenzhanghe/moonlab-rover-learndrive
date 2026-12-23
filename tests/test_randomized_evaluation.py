
import unittest

import numpy as np
import pandas as pd
import torch

from train_ppo import TOTAL_TIMESTEPS

from evaluate_randomized_ppo import (
    SCENARIOS,
    CONTROLLERS,
    classify_scenario,
    load_policies,
    evaluate_all,
    evaluate_scenario,
    validate_records,
    build_summary,
    add_degradation_metrics,
    build_paired_results,
    build_domain_summary,
)


class TestRandomizedEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        torch.set_num_threads(1)

        cls.fixed, cls.randomized = load_policies()

        cls.seeds = (10000, 10001)

        cls.scenarios = {
            "Ideal": (1.0, 1.0),
            "Moderate Both": (0.75, 0.75),
            "Severe Both": (0.25, 0.25),
            "No Turning": (1.0, 0.0),
            "No Drive": (0.0, 1.0),
        }

        cls.records = evaluate_all(
            cls.fixed,
            cls.randomized,
            cls.scenarios,
            cls.seeds,
        )

    def test_checkpoint_timesteps(self):

        self.assertEqual(
            self.fixed.num_timesteps,
            TOTAL_TIMESTEPS,
        )

        self.assertEqual(
            self.randomized.num_timesteps,
            TOTAL_TIMESTEPS,
        )

    def test_scenario_definitions(self):

        self.assertEqual(len(SCENARIOS), 10)

        self.assertEqual(
            SCENARIOS["Ideal"],
            (1.0, 1.0),
        )

        self.assertEqual(
            SCENARIOS["No Drive"],
            (0.0, 1.0),
        )

    def test_controller_names(self):

        self.assertEqual(
            CONTROLLERS,
            (
                "Classical",
                "Fixed PPO",
                "Randomized PPO",
            ),
        )

    def test_domain_classification(self):

        cases = [
            (0.75, 0.75, "In Distribution"),
            (0.5, 1.0, "Training Boundary"),
            (1.0, 1.0, "Training Boundary"),
            (0.25, 1.0, "Out of Distribution"),
            (1.0, 0.0, "Extreme Failure"),
            (0.0, 1.0, "Extreme Failure"),
        ]

        for k_v, k_omega, expected in cases:

            with self.subTest(
                k_v=k_v,
                k_omega=k_omega,
            ):

                self.assertEqual(
                    classify_scenario(k_v, k_omega),
                    expected,
                )

    def test_episode_count(self):

        self.assertEqual(
            len(self.records),
            len(self.scenarios)
            * len(CONTROLLERS)
            * len(self.seeds),
        )

    def test_paired_initial_conditions(self):

        for scenario in self.scenarios:

            for seed in self.seeds:

                selected = [
                    r for r in self.records
                    if r["scenario"] == scenario
                    and r["seed"] == seed
                ]

                self.assertEqual(
                    len(selected),
                    3,
                )

                first = selected[0]

                for record in selected[1:]:

                    self.assertEqual(
                        first["goal"],
                        record["goal"],
                    )

                    self.assertEqual(
                        first["initial_distance"],
                        record["initial_distance"],
                    )

                    np.testing.assert_array_equal(
                        first["trajectory"][0],
                        record["trajectory"][0],
                    )

    def test_duplicate_rejected(self):

        records = (
            self.records + [self.records[0]]
        )

        with self.assertRaises(ValueError):

            validate_records(
                records,
                self.scenarios,
                self.seeds,
            )

    def test_missing_record_rejected(self):

        with self.assertRaises(ValueError):

            validate_records(
                self.records[:-1],
                self.scenarios,
                self.seeds,
            )

    def test_summary_count_and_rates(self):

        summary = build_summary(
            self.records,
            self.scenarios,
            self.seeds,
        )

        self.assertEqual(
            len(summary),
            len(self.scenarios) * 3,
        )

        np.testing.assert_allclose(
            summary["success_rate"]
            + summary["timeout_rate"]
            + summary["out_of_bounds_rate"],
            1.0,
        )

    def test_degradation_metrics(self):

        summary = build_summary(
            self.records,
            self.scenarios,
            self.seeds,
        )

        result = add_degradation_metrics(
            summary
        )

        ideal = result[
            result["scenario"] == "Ideal"
        ]

        np.testing.assert_allclose(
            ideal["success_drop_pp"],
            0.0,
        )

        valid = ideal[
            ideal["mean_success_time"] > 0
        ]

        np.testing.assert_allclose(
            valid["time_change_pct"],
            0.0,
        )

        baseline = ideal.set_index("controller")

        expected = (
            result["controller"].map(
                baseline["success_rate"]
            )
            - result["success_rate"]
        ) * 100.0

        np.testing.assert_allclose(
            result["success_drop_pp"],
            expected,
        )

    def test_paired_count(self):

        paired = build_paired_results(
            self.records,
            self.scenarios,
            self.seeds,
        )

        self.assertEqual(
            len(paired),
            len(self.scenarios) * len(self.seeds),
        )

        self.assertFalse(
            paired.duplicated(
                ["scenario", "seed"]
            ).any()
        )

    def test_paired_difference_and_nan(self):

        paired = build_paired_results(
            self.records,
            self.scenarios,
            self.seeds,
        )

        successful = paired[
            paired["both_success"]
        ]

        failed = paired[
            ~paired["both_success"]
        ]

        self.assertGreater(len(failed), 0)

        self.assertTrue(
            failed["delta_time"].isna().all()
        )

        self.assertTrue(
            failed["delta_path_length"].isna().all()
        )

        np.testing.assert_allclose(
            successful["delta_time"],
            successful["elapsed_time_randomized"]
            - successful["elapsed_time_fixed"],
        )

        np.testing.assert_allclose(
            successful["delta_path_length"],
            successful["path_length_randomized"]
            - successful["path_length_fixed"],
        )

        self.assertFalse(
            (
                paired["randomized_only_success"]
                & paired["fixed_only_success"]
            ).any()
        )

    def test_no_drive_physical_limit(self):

        selected = [
            r for r in self.records
            if r["scenario"] == "No Drive"
        ]

        for record in selected:

            self.assertFalse(record["success"])

            self.assertEqual(
                record["status"],
                "TIMEOUT",
            )

            self.assertAlmostEqual(
                record["path_length"],
                0.0,
            )

            self.assertAlmostEqual(
                record["initial_distance"],
                record["final_error"],
            )

            self.assertAlmostEqual(
                record["elapsed_time"],
                30.0,
            )

    def test_domain_summary(self):

        summary = build_domain_summary(
            self.records
        )

        self.assertEqual(len(summary), 12)

        self.assertEqual(
            summary["episodes"].sum(),
            len(self.records),
        )

    def test_evaluation_does_not_update_models(self):

        models = (
            self.fixed,
            self.randomized,
        )

        snapshots = [
            {
                name: param.detach().clone()
                for name, param in
                model.policy.state_dict().items()
            }
            for model in models
        ]

        timesteps = [
            model.num_timesteps
            for model in models
        ]

        evaluate_scenario(
            self.fixed,
            self.randomized,
            "Severe Turning",
            1.0,
            0.25,
            seeds=(10000,),
        )

        for model, before, steps in zip(
            models,
            snapshots,
            timesteps,
        ):

            after = model.policy.state_dict()

            for name in before:

                self.assertTrue(
                    torch.equal(
                        before[name],
                        after[name],
                    )
                )

            self.assertEqual(
                model.num_timesteps,
                steps,
            )


if __name__ == "__main__":
    unittest.main()
