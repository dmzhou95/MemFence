import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.mprbench import generate, save, stats, validate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data/mprbench.json")
    args = ap.parse_args()
    eps = generate(args.episodes, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save(args.out, eps)
    st = stats(eps)
    st.update(validate(eps))
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w") as f:
        json.dump(st, f, indent=2)
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
