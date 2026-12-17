import unittest
from datetime import datetime,timedelta
from dataclasses import replace
from vrp_research import Quote,ET,replay,select,premium,settlement,assigned

T=datetime(2027,1,4,10,30,tzinfo=ET)


def fixture():
    chain=[]
    for d in (30,45):
        for k,r,delta,bid in [(100,"P",-.25,2),(95,"P",-.15,1),(90,"P",-.1,.3),
                              (105,"C",.15,1),(110,"C",.1,.3)]:
            chain.append(Quote(f"{d}{r}{k}",T.date()+timedelta(days=d),r,k,delta,
                               bid,bid+.1,1,1,T,T,"opra"))
    return dict(at=T,end=T+timedelta(days=31),first_session=True,known_at=T,
                spot=100,chain=chain,prior_closes=[100]*21,iv30=.2,
                spy_return=.02,cash_return=.001,expirations={chain[0].expiry:90})


class Replay(unittest.TestCase):
    def test_ten(self):
        m=fixture()
        l=replay([m])
        self.assertEqual(len(l),10)
        self.assertEqual(l[6],l[8])
        self.assertEqual(l[9][0]["net"],2000)
        self.assertEqual(l[10][0]["net"],100)
        self.assertTrue(l[4][0]["unresolved"])
        self.assertAlmostEqual(l[3][0]["net"],100+86.64-500)
        self.assertLess(replay([m],2)[3][0]["net"],l[3][0]["net"])

    def test_bad_quotes(self):
        m=fixture()
        for change in (dict(feed="indicative"),dict(available=T+timedelta(seconds=1)),
                       dict(bidsize=0),dict(bid=8),dict(timestamp=T-timedelta(seconds=61))):
            self.assertFalse(select(3,T,[replace(q,**change) for q in m["chain"]],100))
        m["known_at"]=T+timedelta(seconds=1)
        self.assertRaises(ValueError,replay,[m])

    def test_wings_and_assignment(self):
        b=fixture()["chain"]
        legs=select(7,T,b,100)
        self.assertEqual(len(legs),4)
        self.assertEqual([settlement(legs,s) for s in (50,100,150)],[500,0,500])
        self.assertFalse(select(7,T,b[:4],100))
        put=select(3,T,b,100)
        self.assertAlmostEqual(assigned(put,b[0].symbol,T,98,99,{b[1].symbol:b[1]}),101.68)

    def test_overlap(self):
        m=fixture()
        n=dict(m,at=m["end"],end=m["end"]+timedelta(days=28),chain=[],
               expirations={m["chain"][-1].expiry:100})
        self.assertEqual(replay([m,n])[4][1]["reason"],"overlap")
