
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_final_validation import (
    HELDOUT_SEEDS,
    FORBIDDEN_SEEDS,
    wilson_interval,
    add_wilson_intervals,
    validate_heldout_seeds,
    run_final_validation,
    save_results,
)

from evaluate_randomized_ppo import (
    SCENARIOS,
    load_policies,
)

from train_ppo import TOTAL_TIMESTEPS


class TestWilsonInterval(unittest.TestCase):

    def test_zero_success(self):

        low, high = wilson_interval(0, 100)

        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(
            high, 0.0369948, places=6
        )

    def test_full_success(self):

        low, high = wilson_interval(100, 100)

        self.assertAlmostEqual(
            low, 0.9630052, places=6
        )
        self.assertEqual(high, 1.0)

    def test_middle_proportion(self):

        low, high = wilson_interval(50, 100)

        self.assertAlmostEqual(
            low, 0.40383, places=5
        )
        self.assertAlmostEqual(
            high, 0.59617, places=5
        )

    def test_invalid_inputs(self):

        invalid_cases = [
            (-1, 100),
            (101, 100),
            (0, 0),
            (0, -1),
            (1.5, 100),
            (1, 10.5),
            (True, 100),
        ]

        for successes, trials in invalid_cases:

            with self.subTest(
                successes=successes,
                trials=trials,
            ):

                with self.assertRaises(ValueError):
                    wilson_interval(
                        successes, trials
                    )

        for z in (0, -1, np.nan, np.inf):

            with self.assertRaises(ValueError):
                wilson_interval(5, 10, z=z)

    def test_interval_bounds(self):

        for n in (1, 10, 30, 100):

            for s in range(n + 1):

                low, high = wilson_interval(s, n)

                self.assertTrue(
                    0.0 <= low <= s / n
                    <= high <= 1.0
                )

    def test_add_wilson_intervals(self):

        original = pd.DataFrame({
            "episodes": [100, 100, 30],
            "success_rate": [0.0, 1.0, 10 / 30],
        })

        result = add_wilson_intervals(original)

        self.assertEqual(
            result["success_count"].tolist(),
            [0, 100, 10],
        )

        self.assertNotIn(
            "success_count",
            original.columns,
        )

        self.assertTrue(
            (
                result["success_ci_low"]
                <= result["success_rate"]
            ).all()
        )

        self.assertTrue(
            (
                result["success_rate"]
                <= result["success_ci_high"]
            ).all()
        )

    def test_inconsistent_success_rate(self):

        df = pd.DataFrame({
            "episodes": [10],
            "success_rate": [0.35],
        })

        with self.assertRaises(ValueError):
            add_wilson_intervals(df)


class TestHeldoutSeeds(unittest.TestCase):

    def test_heldout_definition(self):

        self.assertEqual(
            HELDOUT_SEEDS,
            tuple(range(20000, 20100)),
        )

        self.assertEqual(
            len(HELDOUT_SEEDS), 100
        )

        self.assertFalse(
            set(HELDOUT_SEEDS)
            & set(FORBIDDEN_SEEDS)
        )

    def test_valid_seeds(self):

        seeds = (20000, 20001, 20002)

        self.assertEqual(
            validate_heldout_seeds(seeds),
            seeds,
        )

    def test_invalid_seeds(self):

        invalid_cases = [
            (),
            (20000, 20000),
            (-1,),
            (20000.5,),
            ("20000",),
            (True,),
            (42,),
            (10000,),
            (10029,),
        ]

        for seeds in invalid_cases:

            with self.subTest(seeds=seeds):

                with self.assertRaises(ValueError):
                    validate_heldout_seeds(seeds)


class TestFinalValidation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        torch.set_num_threads(1)

        cls.seeds = HELDOUT_SEEDS[:2]

        cls.fixed, cls.randomized = load_policies()

        cls.before = [
            {
                name: value.detach().cpu().clone()
                for name, value in
                model.policy.state_dict().items()
            }
            for model in (
                cls.fixed,
                cls.randomized,
            )
        ]

        (
            cls.raw,
            cls.summary,
            cls.paired,
            cls.domain_summary,
        ) = run_final_validation(
            cls.fixed,
            cls.randomized,
            scenarios=SCENARIOS,
            seeds=cls.seeds,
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

    def test_episode_count(self):

        self.assertEqual(
            len(self.raw),
            len(SCENARIOS) * 3 * len(self.seeds),
        )

        self.assertFalse(
            self.raw.duplicated(
                ["scenario", "controller", "seed"]
            ).any()
        )

        self.assertEqual(
            set(self.raw["seed"]),
            set(self.seeds),
        )

    def test_summary_structure(self):

        self.assertEqual(len(self.summary), 30)

        self.assertEqual(
            len(self.domain_summary), 12
        )

        for frame in (
            self.summary,
            self.domain_summary,
        ):

            low = frame["success_ci_low"]
            high = frame["success_ci_high"]
            rate = frame["success_rate"]

            self.assertTrue(
                np.isfinite(low).all()
            )

            self.assertTrue(
                np.isfinite(high).all()
            )

            self.assertTrue(
                (
                    (low >= 0)
                    & (low <= rate)
                    & (rate <= high)
                    & (high <= 1)
                ).all()
            )

            np.testing.assert_allclose(
                frame["success_count"]
                / frame["episodes"],
                rate,
            )

        self.assertEqual(
            self.domain_summary["episodes"].sum(),
            len(self.raw),
        )

    def test_paired_count(self):

        self.assertEqual(
            len(self.paired),
            len(SCENARIOS) * len(self.seeds),
        )

        self.assertFalse(
            self.paired.duplicated(
                ["scenario", "seed"]
            ).any()
        )

    def test_paired_outcomes(self):

        paired = self.paired

        both = paired["both_success"]
        fixed = paired["fixed_only_success"]
        randomized = paired[
            "randomized_only_success"
        ]

        both_failure = ~(
            both | fixed | randomized
        )

        counts = (
            both.astype(int)
            + fixed.astype(int)
            + randomized.astype(int)
            + both_failure.astype(int)
        )

        self.assertTrue(
            counts.eq(1).all()
        )

    def test_paired_metrics(self):

        paired = self.paired

        both = paired["both_success"]

        for column in (
            "delta_time",
            "delta_path_length",
        ):

            self.assertTrue(
                paired.loc[
                    ~both, column
                ].isna().all()
            )

            self.assertTrue(
                np.isfinite(
                    paired.loc[both, column]
                ).all()
            )

        for column in (
            "delta_error",
            "delta_reward",
        ):

            self.assertTrue(
                np.isfinite(
                    paired[column]
                ).all()
            )

    def test_initial_distance_consistency(self):

        grouped = self.raw.groupby(
            ["scenario", "seed"]
        )["initial_distance"]

        difference = (
            grouped.max() - grouped.min()
        )

        self.assertTrue(
            np.allclose(difference, 0.0)
        )

    def test_no_drive_physical_limit(self):

        selected = self.raw[
            self.raw["scenario"] == "No Drive"
        ]

        self.assertFalse(
            selected["success"].any()
        )

        np.testing.assert_allclose(
            selected["path_length"], 0.0
        )

        np.testing.assert_allclose(
            selected["initial_distance"],
            selected["final_error"],
        )

    def test_reproducibility(self):

        raw, summary, paired, domain = (
            run_final_validation(
                self.fixed,
                self.randomized,
                scenarios=SCENARIOS,
                seeds=self.seeds,
            )
        )

        pd.testing.assert_frame_equal(
            raw, self.raw
        )

        pd.testing.assert_frame_equal(
            summary, self.summary
        )

        pd.testing.assert_frame_equal(
            paired, self.paired
        )

        pd.testing.assert_frame_equal(
            domain, self.domain_summary
        )

    def test_model_parameters_unchanged(self):

        for model, before in zip(
            (self.fixed, self.randomized),
            self.before,
        ):

            after = model.policy.state_dict()

            self.assertEqual(
                model.num_timesteps,
                TOTAL_TIMESTEPS,
            )

            for name, value in after.items():

                self.assertTrue(
                    torch.equal(
                        before[name],
                        value.detach().cpu(),
                    ),
                    msg=name,
                )

    def test_output_isolation(self):

        with tempfile.TemporaryDirectory() as tmp:

            results = Path(tmp)

            old_file = (
                results
                / "P2.07C_summary.csv"
            )

            old_file.write_text(
                "protected",
                encoding="utf-8",
            )

            save_results(
                self.raw,
                self.summary,
                self.paired,
                self.domain_summary,
                results,
            )

            expected = {
                "P2.08A_episodes.csv",
                "P2.08A_summary.csv",
                "P2.08A_paired.csv",
                "P2.08A_domain_summary.csv",
                old_file.name,
            }

            self.assertEqual(
                {p.name for p in results.iterdir()},
                expected,
            )

            self.assertEqual(
                old_file.read_text(
                    encoding="utf-8"
                ),
                "protected",
            )


if __name__ == "__main__":
    unittest.main()
