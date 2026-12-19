#!/usr/bin/env python3
"""Build an extended pool of short real ShareGPT prompts (distinct from decode_pool)
for sustained mixed-traffic tests: corpus/gen_pool.json (up to 300 items)."""
import json
import os
import random
import sys

import build_corpus as bc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "corpus")


def main():
    convs = bc.load_sharegpt()
    dp = json.load(open(os.path.join(OUT, "decode_pool.json")))
    used_ids = {it["cid"] for v in dp.values() for it in v}
    cand = []
    for c in convs:
        if c["id"] in used_ids:
            continue
        msg = c["messages"]
        q = msg[0]["content"]
        if len(q) < 80:
            continue
        est = sum(len(m["content"]) for m in msg) / 4.3
        if est < 120 or est > 1200:
            continue
        cand.append(c)
    print("cand (rough):", len(cand), flush=True)
    rng = random.Random(424242)
    rng.shuffle(cand)
    out = []
    for c in cand:
        if len(out) >= 300:
            break
        t = bc.ntok(c["messages"])
        if t < 150 or t > 1000:
            continue
        out.append({"cid": c["id"], "tokens": t, "messages": c["messages"]})
        if len(out) % 50 == 0:
            print("...", len(out), flush=True)
    print("gen_pool:", len(out), "tokens min/med/max:",
          min(x["tokens"] for x in out), sorted(x["tokens"] for x in out)[len(out) // 2],
          max(x["tokens"] for x in out), flush=True)
    json.dump(out, open(os.path.join(OUT, "gen_pool.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()