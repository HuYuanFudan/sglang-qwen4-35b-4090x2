#!/usr/bin/env python3
"""Single-stream (conc=1) measurements.

1. prefill curve: real coding/chat prompts at 512 .. 131072 tokens (2 reps each,
   /flush_cache before every request so nothing is prefix-cached).
2. decode pool: 60 short-context real prompts, greedy, 1024 tokens each
   (ignore_eos) -> decode tok/s + accept length + step rate.
3. decode vs context: real prompts at 1k/8k/32k/64k/128k context.
"""
import asyncio
import json
import os
import statistics
import sys

import bench

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
RESULTS = os.path.join(HERE, "results")


def load_corpus():
    coding = json.load(open(os.path.join(CORPUS, "coding.json")))
    chat = json.load(open(os.path.join(CORPUS, "chat.json")))
    byname = {p["name"]: p for p in coding + chat}
    return coding, chat, byname


def dump(path, rows):
    os.makedirs(RESULTS, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


async def prefill_curve(sess, byname):
    rows = []
    for sc in ("coding", "chat"):
        for L in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
            name = f"{sc}_{L}_0"
            p = byname[name]
            reps = 2 if L <= 65536 else 1
            for rep in range(reps):
                await bench.flush_cache(sess)
                m0 = await bench.fetch_metrics(sess)
                r = await bench.chat_stream(sess, p["messages"], max_tokens=16, ignore_eos=True)
                m1 = await bench.fetch_metrics(sess)
                pt = r.get("prompt_tokens", 0)
                row = dict(test="prefill_curve", scenario=sc, target=L, name=name, rep=rep,
                           corpus_tokens=p["tokens"], prompt_tokens=pt, ok=r["ok"],
                           ttft=r.get("ttft"), prefill_tps=(pt / r["ttft"]) if r.get("ttft") else None,
                           d_prefill=m1["prefill_tokens"] - m0["prefill_tokens"],
                           d_cache_hit=m1["eff_device_hit"] - m0["eff_device_hit"],
                           d_decode=m1["decode_tokens"] - m0["decode_tokens"],
                           d_steps=m1["decode_steps"] - m0["decode_steps"],
                           err=r.get("err"))
                rows.append(row)
                print(f"[prefill] {sc:6s} L={L:6d} rep={rep} pt={pt:6d} ttft={row['ttft']:.3f}s "
                      f"prefill={row['prefill_tps'] / 1000:.2f}K tok/s d_prefill={row['d_prefill']} "
                      f"hit={row['d_cache_hit']} ok={row['ok']}", flush=True)
    dump(os.path.join(RESULTS, "single_prefill_curve.jsonl"), rows)
    return rows


async def decode_pool(sess):
    dp = json.load(open(os.path.join(CORPUS, "decode_pool.json")))
    rows = []
    for cat, arr in dp.items():
        for it in arr:
            await bench.flush_cache(sess)
            m0 = await bench.fetch_metrics(sess)
            r = await bench.chat_stream(sess, it["messages"], max_tokens=1024, ignore_eos=True)
            m1 = await bench.fetch_metrics(sess)
            d_steps = m1["decode_steps"] - m0["decode_steps"]
            d_dec = m1["decode_tokens"] - m0["decode_tokens"]
            ct = r.get("completion_tokens", 0)
            row = dict(test="decode_pool", category=cat, cid=it["cid"], corpus_tokens=it["tokens"],
                       prompt_tokens=r.get("prompt_tokens"), completion_tokens=ct, ok=r["ok"],
                       ttft=r.get("ttft"), decode_dur=r.get("decode_dur"), decode_tps=r.get("decode_tps"),
                       chunks=r.get("chunks"), d_decode=d_dec, d_steps=d_steps,
                       accept=(d_dec / d_steps) if d_steps else None,
                       step_hz=(d_steps / r["decode_dur"]) if r.get("decode_dur") else None,
                       err=r.get("err"))
            rows.append(row)
            print(f"[decode ] {cat:9s} {it['cid']:14s} pt={row['prompt_tokens']:4d} dec={ct:4d} "
                  f"ttft={row['ttft']:.2f}s decode={row['decode_tps']:.0f} tok/s steps={d_steps} "
                  f"accept={row['accept'] if row['accept'] else 0:.2f} step/s={row['step_hz'] or 0:.1f}", flush=True)
    dump(os.path.join(RESULTS, "single_decode_pool.jsonl"), rows)
    return rows


async def decode_ctx(sess, byname):
    rows = []
    for sc in ("coding", "chat"):
        for L, out in ((1024, 512), (8192, 512), (32768, 512), (65536, 256), (131072, 256)):
            name = f"{sc}_{L}_0"
            p = byname[name]
            await bench.flush_cache(sess)
            m0 = await bench.fetch_metrics(sess)
            r = await bench.chat_stream(sess, p["messages"], max_tokens=out, ignore_eos=True)
            m1 = await bench.fetch_metrics(sess)
            d_steps = m1["decode_steps"] - m0["decode_steps"]
            d_dec = m1["decode_tokens"] - m0["decode_tokens"]
            pt = r.get("prompt_tokens", 0)
            row = dict(test="decode_ctx", scenario=sc, target=L, name=name, prompt_tokens=pt,
                       completion_tokens=r.get("completion_tokens"), ok=r["ok"], ttft=r.get("ttft"),
                       prefill_tps=(pt / r["ttft"]) if r.get("ttft") else None,
                       decode_dur=r.get("decode_dur"), decode_tps=r.get("decode_tps"),
                       d_steps=d_steps, accept=(d_dec / d_steps) if d_steps else None,
                       step_hz=(d_steps / r["decode_dur"]) if r.get("decode_dur") else None,
                       err=r.get("err"))
            rows.append(row)
            print(f"[dec-ctx] {sc:6s} L={L:6d} pt={pt:6d} ttft={row['ttft']:.2f}s "
                  f"decode={row['decode_tps'] or 0:.0f} tok/s accept={row['accept'] or 0:.2f} "
                  f"step/s={row['step_hz'] or 0:.1f}", flush=True)
    dump(os.path.join(RESULTS, "single_decode_ctx.jsonl"), rows)
    return rows


async def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    coding, chat, byname = load_corpus()
    sess = await bench.make_session(limit=32)
    if what in ("all", "prefill"):
        await prefill_curve(sess, byname)
    if what in ("all", "decode"):
        await decode_pool(sess)
    if what in ("all", "ctx"):
        await decode_ctx(sess, byname)
    await sess.close()


if __name__ == "__main__":
    asyncio.run(main())