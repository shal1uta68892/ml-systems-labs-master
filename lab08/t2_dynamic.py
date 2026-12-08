import json
from common import *

_, test_dl = loaders()
print("backend:", BACKEND)
base = load("baseline")
rows = [report("baseline_fp32", base, test_dl),
        report(f"dynamic_int8_{BACKEND}", dynamic_quantize(base), test_dl)]
json.dump(rows, open(RESULTS / "t2_dynamic.json", "w"), indent=2)