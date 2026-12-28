import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.embed import TfidfEncoder
from memfence.llm import Judge, RuleReader
from memfence.metrics import summarize
from memfence.mprbench import generate
from memfence.objective import FenceConfig
from memfence.patterns import MiningConfig
from memfence.pipeline import METHODS, evaluate_episode


warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--out", default="results/smoke_test.json")
    args = ap.parse_args()
    eps = generate(args.episodes, seed=99)
    cfg = FenceConfig(tau=0.05, budgets=(3, 4, 5), nominal_budget=4, capacity=8, restarts=2, max_rounds=10)
    mining = MiningConfig(samples=6, sigma=0.05, context_size=32, max_calls=200)
    reader, judge = RuleReader(), Judge(None)
    report = {}
    for m in args.methods:
        rows = []
        for ep in eps:
            enc = TfidfEncoder()
            rows += evaluate_episode(ep, m, enc, reader, judge, cfg, mining, seed=0)
        report[m] = summarize(rows)
        print(m, json.dumps(report[m]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
