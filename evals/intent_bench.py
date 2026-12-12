"""Measure raw English GGUF routing, without invoking specialists."""
import json
import time
from pathlib import Path
from backend.compare import SCHEMA, plan
from backend.router import decide, constrain

probes = [
    ("Describe the scene.", []),
    ("Show each player's body keypoints.", ["pose"]),
    ("Segment each ball.", ["segment"]),
    ("Recolor all soccer balls blue.", ["recolor"]),
    ("Estimate surface normals.", ["normals"]),
    ("Read the advertising boards.", ["ocr"]),
    ("Which player is closest to the camera?", ["segment", "depth"]),
]


def normalized(tools):
    result = set(tools)
    if "recolor" in result:
        result.add("segment")
    if "normals" in result:
        result.add("depth")
    return sorted(result)


if __name__ == "__main__":
    cases = json.loads(Path("evals/domain_examples.json").read_text())["cases"]
    rows = []
    requests = [(c["id"], c["query"], ["segment" if t=="regions" else t
                 for t in c["tasks"] if t!="caption"]) for c in cases]
    for key, query, expected in requests + [("soccer", q, t) for q,t in probes]:
        start = time.perf_counter()
        try:
            route = plan(decide(SCHEMA+query))
        except Exception as exc:
            route = {"error": str(exc)}
        actual = normalized(route.get("tools", []))
        row = dict(case=key, query=query, expected=normalized(expected), route=route,
                   matched="error" not in route and actual==normalized(expected),
                   ms=round((time.perf_counter()-start)*1000))
        if "error" not in route:
            row["adjusted"] = constrain(query, route)
            row["adjusted_match"] = normalized(row["adjusted"]["tools"]) == row["expected"]
        rows.append(row)
        print(key, actual, row["matched"], row["ms"], flush=True)
    Path("evals/intent_results.json").write_text(json.dumps(rows, indent=2))
