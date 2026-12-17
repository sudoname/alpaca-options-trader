import unittest

from cost_model import CostConfig
from mean_reversion_options import replay_options
from mean_reversion_replay import Bar
from research_replay import ExecutionModel


class OptionReplayTests(unittest.TestCase):
    def setUp(self):
        self.bars = [Bar('2026-01-05', 99, 100, 90, 99),
                     Bar('2026-01-06', 99, 100, 90, 90),
                     Bar('2026-01-07', 92, 103, 90, 102),
                     Bar('2026-01-08', 101, 103, 99, 102)]
        self.entry, self.exit = self.bars[2].timestamp, self.bars[3].timestamp
        self.symbol = 'SPY260206C00080000'
        self.contracts = {self.entry: self.symbol}
        self.quote = dict(bid=2, ask=2.1, bid_size=4, ask_size=2, quote_age_s=1)
        self.quotes = {(self.entry, self.symbol): self.quote,
                       (self.exit, self.symbol): {**self.quote, 'bid': 3, 'ask': 3.1}}
        self.model = ExecutionModel(cost=CostConfig(overnight_carry_per_contract_per_day=1))

    def test_uses_selected_contract_quotes_and_native_costs(self):
        report = replay_options(self.bars, 'williams', self.contracts, self.quotes,
                                self.model, quantity=3)
        trade, = report['ledger']
        self.assertEqual(trade['purchase']['status'], 'partial')
        self.assertEqual(trade['sale']['filled_qty'], 2)
        self.assertEqual(trade['status'], 'closed')
        self.assertEqual(trade['net_usd'], 169.92)

    def test_zulu_timestamps_close_with_carry(self):
        bars = [Bar(b.timestamp + 'T20:00:00Z', b.open, b.high, b.low, b.close)
                for b in self.bars]
        entry, exit_ = bars[2].timestamp, bars[3].timestamp
        report = replay_options(bars, 'williams', {entry: self.symbol},
                                {(entry, self.symbol): self.quote,
                                 (exit_, self.symbol): {**self.quote, 'bid': 3, 'ask': 3.1}},
                                self.model, quantity=3)
        trade, = report['ledger']
        self.assertEqual(trade['status'], 'closed')
        self.assertEqual(trade['net_usd'], 169.92)

    def test_no_substitute_for_stale_exit_quote(self):
        self.quotes[self.exit, self.symbol]['quote_age_s'] = 61
        report = replay_options(self.bars, 'williams', self.contracts, self.quotes, self.model)
        trade, = report['ledger']
        self.assertEqual(trade['status'], 'exit_unfilled')
        self.assertEqual(trade['remaining_contracts'], 1)
        self.assertIsNone(trade['net_usd'])
