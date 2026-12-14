"""Run the original CPU experiment only when explicitly requested."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_ademamix_toy as toy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT / "configs/toy_plan.json").read_text())
    if (toy.sha(toy.__file__) != plan["controller_sha256"] or toy.CFG != plan["config"]
            or toy.sha(ROOT / "src/vendor/ademamix/ademamix.py") != plan["official_optimizer_sha256"]):
        raise RuntimeError("The toy configuration or code differs from the archived plan.")
    print(json.dumps(plan["config"], indent=2))
    if args.execute:
        toy.OUT.parent.mkdir(parents=True, exist_ok=True)
        toy.FIG.parent.mkdir(parents=True, exist_ok=True)
        toy.main()
