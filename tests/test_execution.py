import unittest

import numpy as np
import pandas as pd

from bl_pension_optimization import ExecutionInputs, run_execution


class TestExecutionOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.execution_inputs = ExecutionInputs(
            nav=1_000_000_000.0,
            periods=4,
            participation_limit=0.20,
            risk_aversion=1e-8,
            spread_bps={"A": 5.0, "B": 6.0},
            temp_impact_coeff={"A": 2.0, "B": 2.5},
            transient_impact_coeff={"A": 1.0, "B": 1.2},
            daily_notional_volume={"A": 120_000_000.0, "B": 80_000_000.0},
            daily_volatility={"A": 0.012, "B": 0.015},
            volume_curve=np.array([0.30, 0.20, 0.30, 0.20], dtype=float),
            smoothness_penalty=0.8,
            min_trade_size=1_000.0,
            auto_horizon_extension=True,
            max_solver_iter=300,
        )

    def test_execution_completion_and_caps(self) -> None:
        trades = pd.Series({"A": 15_000_000.0, "B": -10_000_000.0})
        result = run_execution(trades, self.execution_inputs)
        self.assertTrue(np.isfinite(result.objective_value))
        self.assertGreaterEqual(result.horizon_days, 1)

        for asset in trades.index:
            sched = result.schedules[asset]
            executed = float(sched["trade_notional"].sum())
            self.assertAlmostEqual(executed, float(trades[asset]), delta=1e-1)
            self.assertLessEqual(
                float(np.max(np.abs(sched["participation_rate"]))),
                self.execution_inputs.participation_limit + 1e-7,
            )

    def test_micro_trade_filtered_out(self) -> None:
        # A is below dynamic threshold max(min_trade_size, 1e-4 * ADV) = 12,000.
        trades = pd.Series({"A": 5_000.0, "B": 0.0})
        result = run_execution(trades, self.execution_inputs)
        row_a = result.asset_summary.loc[result.asset_summary["asset"] == "A"].iloc[0]
        self.assertEqual(float(row_a["active"]), 0.0)
        self.assertTrue(
            np.allclose(
                result.schedules["A"]["trade_notional"].to_numpy(dtype=float),
                0.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
