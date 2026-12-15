import json, tempfile, unittest
from datetime import date, timedelta
from pathlib import Path
import momentum_pullback as m


class Study(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.days = [str(date(2025, 1, 2) + timedelta(days=i)) for i in range(203)]
        self.man = dict.fromkeys(
            [
                "adjusted",
                "point_in_time",
                "includes_delisted",
                "complete_calendar",
                "historical_nbbo",
                "event_aligned",
                "complete_chains",
            ],
            True,
        )
        self.man.update(
            source="fixture",
            availability="close",
            adjustment="fixture",
            universe_source="fixture",
            quote_source="fixture",
            sha256={},
        )
        self.save("sessions", "date\n" + "\n".join(self.days))
        self.save(
            "membership", "symbol,first,last\nA," + self.days[0] + "," + self.days[-1]
        )
        self.rows = ["date,symbol,open,high,low,close"]
        for i, d in enumerate(self.days):
            v = "70,71,69,70" if i < 172 else "100,101,99,100"
            if i == 200:
                v = "99,101,97,100"
            if i == 201:
                v = "100,111,98,101"
            if i == 202:
                v = "90,95,89,91"
            self.rows.append(d + ",A," + v)
        self.save("bars", "\n".join(self.rows))
        self.q = [
            "date,symbol,event,contract,type,multiplier,expiry,bid,ask,bid_size,ask_size,delta,event_at,quote_at,delta_at"
        ]
        for i in [201, 202]:
            for event in [
                "open",
                "close",
                f"target/two/{self.days[200]}/A",
                f"target/three/{self.days[200]}/A",
            ]:
                time = {"open": "09:30", "close": "16:00"}.get(event, "12:00")
                stamp = f"{self.days[i]}T{time}:00-04:00"
                self.q.append(
                    f"{self.days[i]},A,{event},X,call,100,2025-09-15,2.9,3,10,10,0.65,{stamp},{stamp},{stamp}"
                )
        self.save("quotes", "\n".join(self.q))

    def save(self, key, data):
        name = key + ".csv"
        (self.path / name).write_bytes(data.encode())
        self.man["sha256"][name] = m.digest(data.encode())
        (self.path / "manifest.json").write_text(json.dumps(self.man))

    def test_pipeline(self):
        result = m.run(self.path)
        json.dumps(result, allow_nan=False)
        self.assertIn("interaction", m.dashboard(result))
        h = result["splits"]["holdout"]
        self.assertEqual(len(h["costs"]), 3)
        a = h["costs"][0]["arms"]
        self.assertEqual(len(a), 8)
        self.assertEqual(a["two"]["trades"][0]["reason"], "target")
        t = a["sma"]["trades"][0]
        self.assertEqual(t["reason"], "gap")
        self.assertAlmostEqual(t["pnl"], -11.30 if m.CALL else -10 * 166)
        self.assertLess(
            h["costs"][5]["arms"]["sma"]["trades"][0]["proceeds"]
            / h["costs"][5]["arms"]["sma"]["trades"][0]["quantity"],
            t["proceeds"] / t["quantity"],
        )
        self.assertEqual(
            h["costs"][5]["contrasts"]["exit_two"]["status"], "underpowered"
        )

    def test_provenance(self):
        self.man["includes_delisted"] = False
        self.save("bars", "")
        with self.assertRaisesRegex(ValueError, "provenance"):
            m.run(self.path)

    def test_integrity(self):
        (self.path / "bars.csv").write_text("")
        with self.assertRaisesRegex(ValueError, "checksum"):
            m.run(self.path)

    def test_missing(self):
        self.save("bars", "\n".join(self.rows[:-1]))
        with self.assertRaisesRegex(ValueError, "missing bars"):
            m.run(self.path)

    def test_causality(self):
        days, bars, *_ = m.acquire(self.path)
        e = m.prepare(days, bars)
        self.assertEqual(list(e), days[-2:])
        bars[days[-1]]["A"].c = 94
        self.assertEqual(e, m.prepare(days, bars))
        self.assertEqual(bars[days[19]]["A"].ema, 70)

    def test_stop_priority(self):
        p = m.Obj(stop=95, target=110, pending=False)
        self.assertEqual(m.trigger(p, m.Obj(o=100, l=92, h=115))[2], "stop")

    def test_trails(self):
        for rule in ["low", "atr"]:
            p = m.Obj(stop=95, high=100)
            for c in [110, 99]:
                m.trail(p, m.Obj(c=c, low=c - 4, atr=1), rule)
            self.assertEqual(p.stop, 106 if rule == "low" else 107)

    def test_match(self):
        ev = {1: [m.Obj(bucket=1, id=i, bounce=i < 2) for i in range(3)]}
        self.assertEqual(m.match(ev, [1]), {0: 2, 1: None})

    def test_bootstrap(self):
        r = m.bootstrap(range(41), {d: [1] for d in range(41)})
        self.assertEqual(r["lower"], 1)
        self.assertEqual(r["valid"], 10000)
        self.assertAlmostEqual(r["p_adj"], 24 * r["p"])

    def test_contract(self):
        q = lambda k, x: m.Obj(
            id=k, expiry=date(2025, 3, 1), bid=2.9, ask=3, bs=1, az=1, delta=x
        )
        self.assertEqual(
            m.choose({"Z": q("Z", 0.6), "B": q("B", 0.7)}, "2025-01-01").id, "B"
        )
        bad = q("X", 0.65)
        bad.bid = 3.1
        self.assertFalse(m.valid(bad))

    def test_boundary(self):
        self.save("membership", f"symbol,first,last\nA,{self.days[0]},{self.days[-2]}")
        self.save("bars", "\n".join(self.rows[:-1]))
        self.save("quotes", "\n".join(self.q[:5]))
        a = m.run(self.path)["splits"]["holdout"]["costs"][0]["arms"]["sma"]
        self.assertEqual(len(a["unresolved"]), 1)
        self.assertFalse(a["trades"])

    def test_fetch(self):
        from unittest.mock import patch
        import io

        def fetch(url, timeout):
            data = (self.path / url.split("/")[-1]).read_bytes()
            f = io.BytesIO(data)
            f.geturl = lambda: url
            return f

        sha = m.digest((self.path / "manifest.json").read_bytes())
        with patch("urllib.request.urlopen", side_effect=fetch):
            m.fetch("https://example.invalid/export", self.path / "copy", sha)
            self.assertEqual(m.acquire(self.path / "copy")[0], self.days)
            with self.assertRaises(ValueError):
                m.fetch("https://example.invalid/export", self.path / "bad", "0" * 64)

    def test_random_replay(self):
        days, bars, quotes, _ = m.acquire(self.path)
        events = m.prepare(days, bars)
        e = events[days[201]][0]
        e.bounce = False
        for arm in ["random_sma", "random_atr"]:
            a = m.replay(days, bars, quotes, events, arm, 5, {e.id})
            self.assertEqual(a["count"], 1)
            self.assertEqual(a["trades"][0]["id"], e.id)

    def test_risk_abstention(self):
        self.rows[202] = self.days[201] + ",A,110,111,98,101"
        self.save("bars", "\n".join(self.rows))
        a = m.run(self.path)["splits"]["holdout"]["costs"][0]["arms"]["sma"]
        self.assertEqual(a["abstentions"]["risk"], 1)
        self.assertFalse(a["trades"])

    def test_next_open(self):
        p = m.Obj(stop=95, target=None, pending=False, high=110)
        m.trail(p, m.Obj(c=99, sma=100), "sma")
        self.assertEqual(m.trigger(p, m.Obj(o=97)), ("open", 97, "close_signal"))

    def test_missing_exit_is_retained(self):
        self.save("quotes", "\n".join(self.q[:5]))
        a = m.run(self.path)["splits"]["holdout"]["costs"][5]["arms"]["sma"]
        self.assertEqual(len(a["unresolved"]), 1)
        self.assertIn("missing executable open", a["missing"][0])
        self.assertFalse(a["trades"])

    def test_expiry_open(self):
        days, bars, quotes, _ = m.acquire(self.path)
        ev = m.prepare(days, bars)
        days = days[:-1] + ["2025-09-08"]
        bars[days[-1]] = {"A": m.Obj(o=101)}
        quotes[days[-1], "A", "open"] = quotes[days[-2], "A", "open"]
        r = m.replay(days, bars, quotes, ev, "sma", 0, set())
        self.assertEqual(r["trades"][0]["reason"], "expiry")

    def test_future_quote(self):
        row = self.q[1].split(",")
        row[-2] = row[-2].replace("09:30", "09:31")
        self.save("quotes", self.q[0] + "\n" + ",".join(row))
        with self.assertRaisesRegex(ValueError, "future"):
            m.acquire(self.path)
