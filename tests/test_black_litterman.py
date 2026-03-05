import unittest

import numpy as np

from black_litterman import (
    BlackLittermanConfig,
    BlackLittermanEngine,
    ConfidenceRegime,
    LinearView,
)


class TestBlackLittermanEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = ["A", "B", "C"]
        self.covariance = np.array(
            [
                [0.040, 0.012, 0.006],
                [0.012, 0.050, 0.010],
                [0.006, 0.010, 0.030],
            ],
            dtype=float,
        )
        self.market_weights = np.array([0.5, 0.3, 0.2], dtype=float)
        self.views = [
            LinearView(
                name="A_vs_B",
                exposures={"A": 1.0, "B": -1.0},
                expected_return=0.02,
                confidence=0.70,
                tags=("equity", "relative"),
            ),
            LinearView(
                name="C_abs",
                exposures={"C": 1.0},
                expected_return=0.03,
                confidence=0.60,
                tags=("rates", "absolute"),
            ),
        ]
        self.regimes = {
            "neutral": ConfidenceRegime(name="neutral"),
            "risk_on": ConfidenceRegime(
                name="risk_on",
                global_confidence_scale=1.10,
                tag_confidence_scale={"equity": 1.20, "rates": 0.90},
            ),
        }

    def test_full_cov_omega_has_non_diagonal_structure(self) -> None:
        config = BlackLittermanConfig(
            tau=0.05,
            risk_aversion=3.0,
            omega_method="idzorek_full_cov",
            regimes=self.regimes,
            active_regime="neutral",
        )
        engine = BlackLittermanEngine(
            assets=self.assets,
            covariance=self.covariance,
            market_weights=self.market_weights,
            config=config,
        )
        result = engine.run(self.views)
        offdiag = np.sum(np.abs(result.omega - np.diag(np.diag(result.omega))))
        self.assertGreater(offdiag, 0.0)
        self.assertTrue(np.allclose(result.omega, result.omega.T))

    def test_regime_changes_effective_confidence(self) -> None:
        neutral_cfg = BlackLittermanConfig(
            omega_method="idzorek_full_cov",
            regimes=self.regimes,
            active_regime="neutral",
        )
        risk_on_cfg = BlackLittermanConfig(
            omega_method="idzorek_full_cov",
            regimes=self.regimes,
            active_regime="risk_on",
        )
        neutral = BlackLittermanEngine(
            assets=self.assets,
            covariance=self.covariance,
            market_weights=self.market_weights,
            config=neutral_cfg,
        ).run(self.views)
        risk_on = BlackLittermanEngine(
            assets=self.assets,
            covariance=self.covariance,
            market_weights=self.market_weights,
            config=risk_on_cfg,
        ).run(self.views)
        self.assertGreater(np.mean(risk_on.view_confidences), np.mean(neutral.view_confidences))

    def test_unknown_view_asset_raises(self) -> None:
        config = BlackLittermanConfig(
            omega_method="idzorek",
            regimes=self.regimes,
            active_regime="neutral",
        )
        engine = BlackLittermanEngine(
            assets=self.assets,
            covariance=self.covariance,
            market_weights=self.market_weights,
            config=config,
        )
        bad_view = LinearView(
            name="bad",
            exposures={"UNKNOWN_ASSET": 1.0},
            expected_return=0.01,
            confidence=0.5,
        )
        with self.assertRaises(KeyError):
            engine.run([bad_view])


if __name__ == "__main__":
    unittest.main()
