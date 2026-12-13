"""Persistent shadow ledger. No broker calls; server adapters supply observed events."""
import sqlite3
import json
import hashlib
from contextlib import closing

class Ledger:
    def __init__(self,path):
        self.path=path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, strategy TEXT NOT NULL, instrument TEXT NOT NULL, kind TEXT NOT NULL, ts TEXT NOT NULL, payload TEXT NOT NULL)")
    def record(self,strategy,instrument,kind,ts,payload,event_id):
        if strategy not in ("williams","triple","combined","baseline","nn","lightgbm"):
            raise ValueError("unknown arm")
        if kind not in ("decision","intent","fill","cancel","reject","mark","abstain"):
            raise ValueError("unknown event")
        if not all(isinstance(x,str) and x.strip() for x in (instrument,ts,event_id)):
            raise ValueError("missing event identity")
        body=json.dumps(payload,sort_keys=True,allow_nan=False)
        row=(event_id,strategy,instrument,kind,ts,body)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT * FROM events WHERE id=?",(event_id,)).fetchone()
            if old:
                if old!=row: raise ValueError("conflicting event identity")
                return False
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",row)
            return True
    def summary(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [dict(strategy=s,instrument=i,kind=k,count=n) for s,i,k,n in db.execute("SELECT strategy,instrument,kind,count(*) FROM events GROUP BY strategy,instrument,kind ORDER BY strategy,instrument,kind")]
def decision_id(strategy,instrument,bar_timestamp,protocol_hash):
    return hashlib.sha256(json.dumps([strategy,instrument,bar_timestamp,protocol_hash],separators=(",",":")).encode()).hexdigest()
