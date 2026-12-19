#!/usr/bin/env python3
"""Warm up every kernel/shape path (prefill chunk sizes, batch buckets, long ctx)
before any measured run.  After this, check /tmp/srv_final.log for new
'device-loaded' lines; measurement runs must not trigger JIT loads."""
import asyncio
import json
import os
import sys
import time

import bench

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")


def load_corpus():
    coding = json.load(open(os.path.join(CORPUS, "coding.json")))
    chat = json.load(open(os.path.join(CORPUS, "chat.json")))
    allp = {}
    for p in coding + chat:
        allp[p["name"]] = p
    return allp


async def main():
    allp = load_corpus()
    sess = await bench.make_session(limit=64)

    # 1) single-stream across all context lengths, both scenarios (short outputs)
    for sc in ("coding", "chat"):
        for L in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
            p = allp[f"{sc}_{L}_0"]
            await bench.flush_cache(sess)
            r = await bench.chat_stream(sess, p["messages"], 32)
            print(f"warm single {p['name']} ok={r['ok']} ttft={r.get('ttft', 0):.2f} ptok={r.get('prompt_tokens')}", flush=True)

    # 2) concurrent prefills: 16 x 8k, 32 x 8k (overload), 16 x 32k
    for name_list, out in (
        ([f"coding_8192_{i}" for i in range(16)], 16),
        ([f"chat_8192_{i}" for i in range(16)], 16),
        ([f"coding_8192_{i}" for i in range(32)], 8),
        ([f"coding_32768_{i}" for i in range(16)], 8),
        ([f"chat_1024_{i}" for i in range(16)], 64),
        ([f"coding_8192_{i}" for i in range(16, 32)], 64),
    ):
        await bench.flush_cache(sess)
        tasks = [bench.chat_stream(sess, allp[n]["messages"], out) for n in name_list]
        rs = await asyncio.gather(*tasks)
        ok = sum(1 for r in rs if r["ok"])
        print(f"warm conc {name_list[0].rsplit('_',1)[0]} n={len(name_list)} out={out} ok={ok}", flush=True)

    # 3) decode across graph buckets: n = 1,2,4,8,16 concurrent 512-token decodes
    dp = json.load(open(os.path.join(CORPUS, "decode_pool.json")))
    items = dp["coding"][:16] + dp["chat"][:16]
    for n in (1, 2, 4, 8, 16):
        await bench.flush_cache(sess)
        tasks = [bench.chat_stream(sess, items[i]["messages"], 256) for i in range(n)]
        rs = await asyncio.gather(*tasks)
        print(f"warm decode n={n} ok={sum(1 for r in rs if r['ok'])} "
              f"avg_tps={sum(r.get('decode_tps',0) for r in rs)/max(n,1):.0f}", flush=True)

    await sess.close()
    print("WARMUP DONE")


if __name__ == "__main__":
    asyncio.run(main())