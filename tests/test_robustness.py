
import unittest

import numpy as np
import pandas as pd

from stable_baselines3 import PPO

from evaluate_robustness import (
    SCENARIOS,
    CONTROLLERS,
    load_fixed_policy,
    evaluate_scenario,
    evaluate_all_scenarios,
    validate_records,
    build_robustness_summary,
    add_degradation_metrics,
    build_paired_results,
)


class DummyPolicy:

    def predict(self, obs, deterministic=True):

        return np.array(
            [-1.0, 0.0],
            dtype=np.float32,
        ), None


class TestRobustness(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.seeds = (10000, 10001)

        cls.scenarios = {
            "Ideal": (1.0, 1.0),
            "Reduced Both": (0.5, 0.5),
        }

        cls.records = evaluate_all_scenarios(
            DummyPolicy(),
            scenarios=cls.scenarios,
            seeds=cls.seeds,
        )

    # -----------------------------------------
    # 1. Scenario definitions
    # -----------------------------------------

    def test_scenario_definitions(self):

        expected = {
            "Ideal": (1.0, 1.0),
            "Reduced Drive": (0.5, 1.0),
            "Reduced Turning": (1.0, 0.5),
            "Reduced Both": (0.5, 0.5),
            "No Turning": (1.0, 0.0),
        }

        self.assertEqual(SCENARIOS, expected)

    # -----------------------------------------
    # 2. Episode count
    # -----------------------------------------

    def test_episode_count(self):

        expected = (
            len(self.scenarios)
            * len(self.seeds)
            * len(CONTROLLERS)
        )

        self.assertEqual(
            len(self.records),
            expected,
        )

    # -----------------------------------------
    # 3. Controller names
    # -----------------------------------------

    def test_controller_names(self):

        names = {
            r["controller"]
            for r in self.records
        }

        self.assertEqual(
            names,
            set(CONTROLLERS),
        )

    # -----------------------------------------
    # 4. Initial condition fairness
    # -----------------------------------------

    def test_paired_initial_conditions(self):

        for seed in self.seeds:

            selected = [
                r for r in self.records
                if r["seed"] == seed
            ]

            self.assertEqual(
                len(selected),
                len(self.scenarios)
                * len(CONTROLLERS),
            )

            reference = selected[0]

            for record in selected[1:]:

                np.testing.assert_allclose(
                    record["trajectory"][0],
                    reference["trajectory"][0],
                    rtol=0.0,
                    atol=1e-8,
                )

                np.testing.assert_allclose(
                    record["goal"],
                    reference["goal"],
                    rtol=0.0,
                    atol=1e-8,
                )

                self.assertAlmostEqual(
                    record["initial_distance"],
                    reference["initial_distance"],
                )

    # -----------------------------------------
    # 5. Changed dynamics
    # -----------------------------------------

    def test_changed_dynamics(self):

        ideal_records = evaluate_scenario(
            DummyPolicy(),
            "Ideal",
            1.0,
            1.0,
            seeds=(10000,),
        )

        reduced_records = evaluate_scenario(
            DummyPolicy(),
            "Reduced Both",
            0.5,
            0.5,
            seeds=(10000,),
        )

        ideal = next(
            r for r in ideal_records
            if r["controller"] == "Classical"
        )

        reduced = next(
            r for r in reduced_records
            if r["controller"] == "Classical"
        )

        ideal_xy = np.asarray(
            ideal["trajectory"],
            dtype=float,
        )[:, :2]

        reduced_xy = np.asarray(
            reduced["trajectory"],
            dtype=float,
        )[:, :2]

        ideal_step = np.linalg.norm(
            ideal_xy[1] - ideal_xy[0]
        )

        reduced_step = np.linalg.norm(
            reduced_xy[1] - reduced_xy[0]
        )

        self.assertGreater(
            ideal_step,
            0.0,
        )

        self.assertAlmostEqual(
            reduced_step,
            0.5 * ideal_step,
            places=6,
        )

    # -----------------------------------------
    # 6. Summary rows
    # -----------------------------------------

    def test_summary_rows(self):

        summary = build_robustness_summary(
            self.records,
            self.scenarios,
            self.seeds,
        )

        expected = (
            len(self.scenarios)
            * len(CONTROLLERS)
        )

        self.assertEqual(
            len(summary),
            expected,
        )

        self.assertTrue(
            summary["episodes"]
            .eq(len(self.seeds))
            .all()
        )

    # -----------------------------------------
    # 7. Status rates
    # -----------------------------------------

    def test_status_rates(self):

        summary = build_robustness_summary(
            self.records,
            self.scenarios,
            self.seeds,
        )

        columns = [
            "success_rate",
            "out_of_bounds_rate",
            "timeout_rate",
        ]

        rates = summary[columns].to_numpy(
            dtype=float
        )

        self.assertTrue(
            np.isfinite(rates).all()
        )

        self.assertTrue(
            ((rates >= 0.0) & (rates <= 1.0)).all()
        )

        np.testing.assert_allclose(
            rates.sum(axis=1),
            1.0,
        )

    # -----------------------------------------
    # 8. Missing records
    # -----------------------------------------

    def test_missing_record_rejected(self):

        with self.assertRaises(ValueError):

            validate_records(
                self.records[:-1],
                self.scenarios,
                self.seeds,
            )

        # Both controllers missing the same seed.
        # This must also be rejected.

        incomplete = [
            r for r in self.records
            if not (
                r["scenario"] == "Ideal"
                and r["seed"] == self.seeds[0]
            )
        ]

        with self.assertRaises(ValueError):

            validate_records(
                incomplete,
                self.scenarios,
                self.seeds,
            )

    # -----------------------------------------
    # 9. Duplicate records
    # -----------------------------------------

    def test_duplicate_record_rejected(self):

        with self.assertRaises(ValueError):

            validate_records(
                self.records + [self.records[0]],
                self.scenarios,
                self.seeds,
            )

    # -----------------------------------------
    # 10. Paired results
    # -----------------------------------------

    def test_paired_count(self):

        paired = build_paired_results(
            self.records,
            self.scenarios,
            self.seeds,
        )

        expected = (
            len(self.scenarios)
            * len(self.seeds)
        )

        self.assertEqual(
            len(paired),
            expected,
        )

        self.assertFalse(
            paired.duplicated(
                subset=["scenario", "seed"]
            ).any()
        )

    # -----------------------------------------
    # 11. Failed pair metrics
    # -----------------------------------------

    def test_failed_pair_time_is_nan(self):

        paired = build_paired_results(
            self.records,
            self.scenarios,
            self.seeds,
        )

        failed = paired[
            ~paired["both_success"]
        ]

        self.assertGreater(
            len(failed),
            0,
        )

        self.assertTrue(
            failed["delta_time"].isna().all()
        )

        self.assertTrue(
            failed["delta_path_length"]
            .isna()
            .all()
        )

        self.assertTrue(
            np.isfinite(
                failed["delta_error"]
            ).all()
        )

        self.assertTrue(
            np.isfinite(
                failed["delta_reward"]
            ).all()
        )

    # -----------------------------------------
    # 12. Degradation metrics
    # -----------------------------------------

    def test_degradation_metrics(self):

        summary = pd.DataFrame({
            "scenario": [
                "Ideal",
                "Reduced Both",
                "Ideal",
                "Reduced Both",
            ],
            "controller": [
                "Classical",
                "Classical",
                "Fixed PPO",
                "Fixed PPO",
            ],
            "success_rate": [
                1.0, 0.8, 1.0, 0.6
            ],
            "mean_success_time": [
                4.0, 6.0, 3.0, 6.0
            ],
        })

        result = add_degradation_metrics(
            summary
        )

        np.testing.assert_allclose(
            result["success_drop_pp"],
            [0.0, 20.0, 0.0, 40.0],
        )

        np.testing.assert_allclose(
            result["time_change_pct"],
            [0.0, 50.0, 0.0, 100.0],
        )

    # -----------------------------------------
    # 13. No successful episodes
    # -----------------------------------------

    def test_no_success_time_remains_nan(self):

        summary = pd.DataFrame({
            "scenario": [
                "Ideal",
                "Ideal",
                "No Turning",
            ],
            "controller": [
                "Classical",
                "Fixed PPO",
                "Classical",
            ],
            "success_rate": [
                1.0, 1.0, 0.0
            ],
            "mean_success_time": [
                4.0, 3.0, np.nan
            ],
        })

        result = add_degradation_metrics(
            summary
        )

        self.assertAlmostEqual(
            result.iloc[2]["success_drop_pp"],
            100.0,
        )

        self.assertTrue(
            np.isnan(
                result.iloc[2]["time_change_pct"]
            )
        )

    # -----------------------------------------
    # 14. Fixed checkpoint
    # -----------------------------------------

    def test_fixed_checkpoint_load(self):

        model = load_fixed_policy()

        self.assertIsInstance(
            model,
            PPO,
        )

        self.assertEqual(
            model.device.type,
            "cpu",
        )

        self.assertEqual(
            model.num_timesteps,
            102400,
        )

        for name, value in (
            model.policy.state_dict().items()
        ):

            self.assertTrue(
                np.isfinite(
                    value.detach().cpu().numpy()
                ).all(),
                msg=f"Non-finite parameter: {name}",
            )

    # -----------------------------------------
    # 15. Evaluation must not update model
    # -----------------------------------------

    def test_evaluation_does_not_update_model(self):

        model = load_fixed_policy()

        before = {
            name: value.detach().cpu().numpy().copy()
            for name, value
            in model.policy.state_dict().items()
        }

        timesteps_before = model.num_timesteps

        evaluate_all_scenarios(
            model,
            scenarios=SCENARIOS,
            seeds=(10000,),
        )

        after = model.policy.state_dict()

        self.assertEqual(
            set(before),
            set(after),
        )

        for name, original in before.items():

            current = (
                after[name]
                .detach()
                .cpu()
                .numpy()
            )

            np.testing.assert_array_equal(
                original,
                current,
                err_msg=f"Parameter changed: {name}",
            )

        self.assertEqual(
            model.num_timesteps,
            timesteps_before,
        )


if __name__ == "__main__":
    unittest.main()
