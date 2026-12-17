from vrp_capture import capture, ET
from datetime import datetime
from pathlib import Path
import tempfile
import unittest


class Capture(unittest.TestCase):
    def test_pages_and_denial(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"raw.json"
            def get(path,params):
                if "stocks" in path:
                    return {"quote":{"bp":99}}
                self.assertEqual(params["feed"],"opra")
                self.assertEqual(params["expiration_date_gte"],"2027-01-26")
                self.assertEqual(params["expiration_date_lte"],"2027-02-20")
                return dict(snapshots={"a":{}},next_page_token=None if "page_token" in params else "b")
            now=lambda:datetime(2027,1,1,tzinfo=ET)
            self.assertRaises(ValueError,capture,lambda *args:{},p,now)
            self.assertFalse(p.exists())
            self.assertEqual(capture(get,p,now),2)
            self.assertRaises(FileExistsError,capture,get,p,now)
