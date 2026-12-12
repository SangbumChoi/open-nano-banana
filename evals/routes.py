import json
from pathlib import Path
from time import perf_counter
from backend.router import small_route
from backend.compare import parse_route
from backend.planning import plan_query

cases = json.loads(Path("evals/domain_examples.json").read_text())["cases"]
saved = json.loads(Path("frontend/snapshot.json").read_text())
report = {}
for c in cases:
    key, query = c["id"], c["query"]
    start = perf_counter()
    raw = small_route(query)
    ms = round((perf_counter()-start)*1000)
    slm = parse_route(raw)
    vlm = parse_route(saved[key]["route"])
    rules = [n.task for n in plan_query(query)]
    report[key] = dict(slm=slm, ms=ms, rules=rules, expected=c["tasks"], vlm=vlm)
    print(key, ms, slm, flush=True)
Path("frontend/routes.json").write_text(json.dumps(report, indent=2))
