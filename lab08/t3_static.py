import json
from common import *

_, test_dl = loaders()
print("backend:", BACKEND)
base = load("baseline")
q = static_quantize(base, calib_loader(500))
rows = [report("baseline_fp32", base, test_dl),
        report(f"static_int8_{BACKEND}", q, test_dl)]
json.dump(rows, open(RESULTS / "t3_static.json", "w"), indent=2)