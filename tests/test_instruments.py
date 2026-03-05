import unittest

import numpy as np

from instruments import HAS_QUANTLIB, FixedIncomeInstrument, SwapInstrument, build_demo_portfolio


class TestInstrumentBridge(unittest.TestCase):
    def test_portfolio_bridge_shapes_and_weights(self) -> None:
        nav = 5_000_000_000.0
        _, portfolio = build_demo_portfolio(nav=nav)
        bridge = portfolio.to_black_litterman_bridge(nav=nav)

        self.assertGreater(len(bridge.assets), 0)
        self.assertEqual(len(bridge.assets), len(bridge.asset_class))
        self.assertAlmostEqual(float(np.sum(bridge.current_weights)), 1.0, places=6)
        self.assertEqual(bridge.lower_bounds.shape, bridge.upper_bounds.shape)

    def test_cash_holdings_identification(self) -> None:
        _, portfolio = build_demo_portfolio()
        cash_map = portfolio.identify_cash_holdings_by_currency()
        self.assertIn("USD", cash_map)
        self.assertGreater(len(cash_map["USD"]), 0)

    @unittest.skipUnless(HAS_QUANTLIB, "QuantLib not available")
    def test_quantlib_enabled_instruments_price(self) -> None:
        _, portfolio = build_demo_portfolio()
        tested_bond = False
        tested_swap = False

        for h in portfolio.holdings:
            inst = h.instrument
            if isinstance(inst, FixedIncomeInstrument) and inst.use_quantlib and not tested_bond:
                clean = inst.calc_clean_market_price()
                dirty = inst.calc_dirty_market_price()
                self.assertTrue(np.isfinite(clean))
                self.assertTrue(np.isfinite(dirty))
                tested_bond = True
            if isinstance(inst, SwapInstrument) and inst.use_quantlib and not tested_swap:
                npv = inst.npv_per_notional()
                self.assertTrue(np.isfinite(npv))
                tested_swap = True
            if tested_bond and tested_swap:
                break

        self.assertTrue(tested_bond)
        self.assertTrue(tested_swap)


if __name__ == "__main__":
    unittest.main()
