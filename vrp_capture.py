"""Explicit, read-only, OPRA-only SPY data export. No scheduler or order endpoints."""
import json
from datetime import datetime, timedelta
from pathlib import Path
from vrp_research import ET


def capture(get, destination, clock=lambda: datetime.now(ET)):
    """get(path, params) must be an authenticated Alpaca market-data GET."""
    start = clock()
    day = start.astimezone(ET).date()
    path = "/v1beta1/options/snapshots/SPY"
    params = {"feed":"opra", "limit":1000, "expiration_date_gte":str(day+timedelta(days=25)),
              "expiration_date_lte":str(day+timedelta(days=50))}
    pages = []
    seen = set()
    while True:
        raw = get(path,dict(params))
        if not raw.get("snapshots"):
            raise ValueError("missing OPRA chain")
        pages.append(dict(available=clock().isoformat(),data=raw["snapshots"]))
        token = raw.get("next_page_token")
        if not token:
            break
        if token in seen:
            raise ValueError("pagination cycle")
        seen.add(token)
        params["page_token"] = token
    stock = get("/v2/stocks/SPY/quotes/latest",{"feed":"sip"})["quote"]
    record = dict(source="alpaca",feed="opra",underlying_feed="sip",started=start.isoformat(),
                  available=clock().isoformat(),underlying=stock,pages=pages)
    with Path(destination).open("x",encoding="utf8") as f:
        json.dump(record,f,allow_nan=False)
    return len(pages)


def export(destination):
    import os
    import requests
    headers = {"APCA-API-KEY-ID":os.environ["APCA_API_KEY_ID"],
               "APCA-API-SECRET-KEY":os.environ["APCA_API_SECRET_KEY"]}

    def get(path,params):
        r = requests.get("https://data.alpaca.markets"+path,params=params,headers=headers,
                         timeout=15,allow_redirects=False)
        if r.status_code != 200:
            raise RuntimeError(f"market data unavailable ({r.status_code})")
        return r.json()
    return capture(get,destination)
