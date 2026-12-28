import argparse
import json
import os
import sys
import warnings
import time
from dataclasses import fields

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from memfence.data import StateAnnotator, load_factconsolidation, load_locomo, load_longmemeval, make_probes
from memfence.embed import build_encoder
from memfence.llm import ChatClient, Judge, Reader, RuleReader
from memfence.metrics import summarize
from memfence.mprbench import load as load_mpr
from memfence.objective import FenceConfig
from memfence.patterns import MiningConfig
from memfence.pipeline import METHODS, READ_MODES, evaluate_episode


def load_dataset(cfg, annotator):
    name = cfg["dataset"]
    path = cfg["data_path"]
    if name == "mprbench":
        return load_mpr(path)
    if name == "longmemeval":
        eps = load_longmemeval(path, cfg.get("limit"))
    elif name == "locomo":
        eps = load_locomo(path)
    elif name == "factconsolidation":
        eps = load_factconsolidation(path, **cfg.get("fields", {}))
    else:
        raise ValueError(name)
    out = []
    for ep in eps:
        ep = annotator.annotate(ep)
        cutoff = max(r.time for r in ep.records) if cfg.get("probe_cutoff", "all") == "all" else None
        ep.probes = make_probes(ep, cutoff)
        out.append(ep)
    return out


warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--read-mode", choices=READ_MODES, default="none")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    fence_keys = {f.name for f in fields(FenceConfig)}
    fcfg = FenceConfig(**{k: (tuple(v) if k == "budgets" else v) for k, v in cfg.get("fence", {}).items() if k in fence_keys})
    mcfg = MiningConfig(**cfg.get("mining", {}))
    encoder = build_encoder(cfg)
    if cfg.get("reader", {}).get("kind") == "rule":
        reader, judge, annotator = RuleReader(), Judge(None), None
    else:
        rc = cfg["reader"]
        reader = Reader(ChatClient(rc["model"], rc.get("base_url", "http://localhost:8000/v1"), cache_path=os.path.join(cfg.get("cache_dir", "cache"), "reader.sqlite")))
        jc = cfg.get("judge")
        judge = Judge(ChatClient(jc["model"], jc.get("base_url", "https://api.openai.com/v1"), max_tokens=4, cache_path=os.path.join(cfg.get("cache_dir", "cache"), "judge.sqlite"))) if jc else Judge(None)
        ac = cfg.get("annotator", rc)
        annotator = StateAnnotator(ChatClient(ac["model"], ac.get("base_url", rc.get("base_url")), max_tokens=512, cache_path=os.path.join(cfg.get("cache_dir", "cache"), "annotator.sqlite")))
    episodes = load_dataset(cfg, annotator)
    if cfg.get("max_episodes"):
        episodes = episodes[: cfg["max_episodes"]]
    t0 = time.time()
    rows = []
    for ep in episodes:
        if cfg.get("encoder_backend") == "tfidf":
            encoder = build_encoder(cfg)
        rows += evaluate_episode(ep, args.method, encoder, reader, judge, fcfg, mcfg, seed=args.seed, noise=args.noise, budget=args.budget, read_mode=args.read_mode)
    summ = summarize(rows)
    summ["seconds"] = time.time() - t0
    out = args.out or os.path.join("results", f"{cfg['dataset']}_{args.method}_{args.read_mode}_s{args.seed}_n{args.noise}.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
