"""Pack the measured results into site/data.js, so the pages work by just opening them."""
import json
from pathlib import Path

runs = {f.stem: json.loads(f.read_text())["history"]
        for f in sorted(Path("results").glob("*.json")) if f.stem != "analysis"}
analysis = json.loads(Path("results/analysis.json").read_text())
main = analysis["main"]

out = dict(
    runs={name: dict(step=[r["step"] for r in h],
                     train=[round(r["train_acc"], 4) for r in h],
                     test=[round(r["test_acc"], 4) for r in h],
                     size=[round(r["knob_size"]) for r in h]) for name, h in runs.items()},
    views={k: {s: [[round(v, 2) for v in xy] for xy in pts] for s, pts in steps.items()}
           for k, steps in main["views"].items()},
    circles={s: round(sum(row[k - 1] for k in main["circles"]), 4)
             for s, row in main["strength_over_time"].items()},
    strength={name: [round(v, 4) for v in analysis[name]["strength"]] for name in ("main", "no-decay", "scrambled")},
)
Path("site/data.js").write_text("const DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("site/data.js", Path("site/data.js").stat().st_size // 1024, "KB")
