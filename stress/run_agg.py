#!/usr/bin/env python3
"""Aggregate (multi-request) stress tests.

A. decode sweep  : conc in [1,2,4,8,12,16,20,24,32], distinct short real prompts,
                   max_tokens=512 ignore_eos.  -> aggregate decode tok/s, step/s, accept.
B. prefill sweep : conc in [1,2,4,8,12,16,24,32], distinct ~8192-token real prompts,
                   max_tokens=16 ignore_eos.   -> aggregate prefill tok/s, TTFT dist.
C. prefill length sweep @ conc=16 (and 8 for 128k): 1024..131072.

All levels: /flush_cache first, idle-wait, Sampler(0.1s), server-log contamination check.
"""
import asyncio
import json
import os
import statistics
import sys
import time

import bench

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
RESULTS = os.path.join(HERE, "results")
SRV_LOG = "/tmp/srv_final.log"


def load_all():
    coding = json.load(open(os.path.join(CORPUS, "coding.json")))
    chat = json.load(open(os.path.join(CORPUS, "chat.json")))
    pool = json.load(open(os.path.join(CORPUS, "decode_pool.json")))
    dec_items = []
    for cat in ("coding", "chat", "reasoning"):
        dec_items += pool[cat]
    byname = {p["name"]: p for p in coding + chat}
    return coding, chat, dec_items, byname


def interleave(a, b):
    out = []
    for i in range(max(len(a), len(b))):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
    return out


class LogWatch:
    def __init__(self):
        try:
            self.off = os.path.getsize(SRV_LOG)
        except OSError:
            self.off = 0

    def check(self):
        try:
            with open(SRV_LOG, "rb") as f:
                f.seek(self.off)
                data = f.read().decode(errors="ignore")
        except OSError:
            return {"chat": 0, "generate": 0, "other": 0}
        chat = gen = other = 0
        for line in data.splitlines():
            if "POST " not in line:
                continue
            if "/flush_cache" in line:
                continue
            if "/v1/chat/completions" in line:
                chat += 1
            elif "/generate" in line:
                gen += 1
            else:
                other += 1
        return {"chat": chat, "generate": gen, "other": other}

    def reset(self):
        try:
            self.off = os.path.getsize(SRV_LOG)
        except OSError:
            self.off = 0


def pts_of(snaps):
    return [(t, m) for t, m in snaps if isinstance(m, dict) and "err" not in m]


def slope(pts, key):
    tot = 0.0
    dt = 0.0
    for (t0, m0), (t1, m1) in zip(pts, pts[1:]):
        d = m1.get(key, 0) - m0.get(key, 0)
        dtt = t1 - t0
        if dtt > 0 and d >= 0:
            tot += d
            dt += dtt
    return tot / dt if dt > 0 else None


def window(pts, t0, t1):
    return [p for p in pts if t0 <= p[0] <= t1]


def pctl(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return vals[min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))]


async def wait_idle(sess, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = await bench.fetch_metrics(sess)
        if m["running"] == 0 and m["queue"] == 0:
            return True
        await asyncio.sleep(0.2)
    return False


async def run_level(sess, items, max_tokens, test, level_meta, sample_iv=0.1):
    """Flush, launch all items at once, measure with background sampler."""
    await bench.flush_cache(sess)
    await wait_idle(sess)
    lw = LogWatch()
    samp = bench.Sampler(sess, sample_iv)
    samp.start()
    m0 = await bench.fetch_metrics(sess)
    t_launch = time.perf_counter()
    tasks = [asyncio.create_task(bench.chat_stream(sess, it["messages"], max_tokens=max_tokens,
                                                   ignore_eos=True, meta={"name": it.get("name") or it.get("cid")}))
             for it in items]
    res = await asyncio.gather(*tasks)
    t_done = time.perf_counter()
    await asyncio.sleep(0.35)  # let log lines flush
    snaps = await samp.stop()
    m1 = await bench.fetch_metrics(sess)
    cnt = lw.check()
    ok = [r for r in res if r.get("ok")]
    # ---------------- request-level ----------------
    ttfts = [r["ttft"] for r in ok]
    e2es = [r["e2e"] for r in ok]
    pts = pts_of(snaps)
    running_peak = max((m.get("running", 0) for _, m in pts), default=0)
    queue_peak = max((m.get("queue", 0) for _, m in pts), default=0)
    total_pt = sum(r.get("prompt_tokens", 0) for r in ok)
    total_ct = sum(r.get("completion_tokens", 0) for r in ok)
    max_ttft = max(ttfts) if ttfts else 0.0
    first_ttft = min(ttfts) if ttfts else 0.0
    prefill_wall_agg_tps = total_pt / max_ttft if max_ttft > 0 else None
    # decode steady: from all-prefilled to first-finish
    t_all_prefilled = max((r["t0"] + r["ttft"] for r in ok), default=0)
    t_first_finish = min((r["t1"] for r in ok), default=0)
    t_first_decode = min((r["t0"] + r["ttft"] for r in ok), default=0)
    t_last_finish = max((r["t1"] for r in ok), default=0)
    steady = window(pts, t_all_prefilled + 0.05, t_first_finish - 0.1)
    full = window(pts, t_launch, t_done)
    d_steady = {}
    if len(steady) >= 4 and t_first_finish > t_all_prefilled + 0.3:
        dt_s = steady[-1][0] - steady[0][0]
        d_steady = {
            "win": dt_s,
            "decode_tps": slope(steady, "decode_tokens"),
            "steps_hz": slope(steady, "decode_steps"),
            "prefill_tps": slope(steady, "prefill_tokens"),
        }
        if d_steady["decode_tps"] is not None and d_steady["steps_hz"]:
            d_steady["accept"] = d_steady["decode_tps"] / d_steady["steps_hz"]
    full_tps = {
        "decode_tps": slope(full, "decode_tokens"),
        "steps_hz": slope(full, "decode_steps"),
        "prefill_tps": slope(full, "prefill_tokens"),
    }
    if full_tps["decode_tps"] is not None and full_tps["steps_hz"]:
        full_tps["accept"] = full_tps["decode_tps"] / full_tps["steps_hz"]
    sp = {
        "test": test,
        **level_meta,
        "n": len(items),
        "n_ok": len(ok),
        "max_tokens": max_tokens,
        "total_prompt_tokens": total_pt,
        "total_completion_tokens": total_ct,
        "wall_s": t_last_finish - t_launch,
        "prefill_wall_s": max_ttft,
        "agg_prefill_tps": prefill_wall_agg_tps,
        "ttft_p50": statistics.median(ttfts) if ttfts else None,
        "ttft_p90": pctl(ttfts, 0.9),
        "ttft_max": max_ttft,
        "e2e_p50": statistics.median(e2es) if e2es else None,
        "e2e_max": max(e2es) if e2es else None,
        "decode_tps_wall": total_ct / (t_last_finish - min(r["t0"] for r in ok)) if ok else None,
        "decode_tps_steady_window": total_ct / (t_last_finish - t_first_decode) if ok and t_last_finish > t_first_decode else None,
        "running_peak": running_peak,
        "queue_peak": queue_peak,
        "steady": d_steady,
        "full_window": full_tps,
        "metrics_d_prefill": m1["prefill_tokens"] - m0["prefill_tokens"],
        "metrics_d_cache_hit": m1["eff_device_hit"] - m0["eff_device_hit"] + m1["eff_host_hit"] - m0["eff_host_hit"],
        "metrics_d_decode": m1["decode_tokens"] - m0["decode_tokens"],
        "metrics_d_steps": m1["decode_steps"] - m0["decode_steps"],
        "log_foreign_posts": (cnt["generate"] + cnt["other"]),
        "log_chat_posts": cnt["chat"],
        "errs": [r.get("err") for r in res if not r.get("ok")][:5],
    }
    per_req = [dict(name=r.get("name"), ok=r.get("ok"), pt=r.get("prompt_tokens"), ct=r.get("completion_tokens"),
                    ttft=r.get("ttft"), e2e=r.get("e2e"), decode_tps=r.get("decode_tps"))
               for r in res]
    # compact timeseries (rounded) for later plotting
    ts = []
    t_ref = pts[0][0] if pts else t_launch
    for t, m in pts:
        ts.append([round(t - t_ref, 3), round(m.get("prefill_tokens", 0)), round(m.get("decode_tokens", 0)),
                   round(m.get("decode_steps", 0)), m.get("running", 0), m.get("queue", 0),
                   round(m.get("prefill_cache_tokens", 0))])
    return sp, per_req, ts


def summarize_line(sp):
    st = sp["steady"]
    return (f"[{sp['test']}] {sp.get('label', ''):28s} n={sp['n']:2d} ok={sp['n_ok']:2d} "
            f"prefill={sp['agg_prefill_tps'] / 1000 if sp['agg_prefill_tps'] else 0:5.1f}K(tok/s wall) "
            f"ttft p50={sp['ttft_p50'] or 0:.2f} max={sp['ttft_max'] or 0:.2f}s | "
            f"decode steady={st.get('decode_tps') or 0:6.0f} tok/s steps={st.get('steps_hz') or 0:5.0f}/s "
            f"accept={st.get('accept') or 0:.2f} win={st.get('win') or 0:.1f}s | "
            f"decode wall={sp['decode_tps_wall'] or 0:6.0f} | run_peak={sp['running_peak']:.0f} q_peak={sp['queue_peak']:.0f} "
            f"foreign={sp['log_foreign_posts']} chatlog={sp['log_chat_posts']}")


async def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    coding, chat, dec_items, byname = load_all()
    os.makedirs(RESULTS, exist_ok=True)
    sess = await bench.make_session(limit=64)

    async def record(path, sp, per_req, ts):
        with open(path, "a") as f:
            f.write(json.dumps({"summary": sp, "per_req": per_req}, ensure_ascii=False) + "\n")
        tsp = os.path.join(RESULTS, "ts_" + os.path.basename(path).replace(".jsonl", "") + f"_{sp.get('label', 'x').replace('/', '_')}.json")
        json.dump(ts, open(tsp, "w"))
        print(summarize_line(sp), flush=True)

    # ---------------- A. decode conc sweep ----------------
    if what in ("all", "decode"):
        path = os.path.join(RESULTS, "agg_decode.jsonl")
        open(path, "w").close()
        for n in (1, 2, 4, 8, 12, 16, 20, 24, 32):
            items = dec_items[:n]
            sp, per_req, ts = await run_level(sess, items, 512, "agg_decode", {"label": f"conc={n}"})
            await record(path, sp, per_req, ts)

    # ---------------- B. prefill conc sweep ----------------
    if what in ("all", "prefill"):
        path = os.path.join(RESULTS, "agg_prefill.jsonl")
        open(path, "w").close()
        c8 = [byname[f"coding_8192_{i}"] for i in range(32)]
        h8 = [byname[f"chat_8192_{i}"] for i in range(32)]
        pool8 = interleave(c8, h8)
        for n in (1, 2, 4, 8, 12, 16, 24, 32):
            items = pool8[:n]
            sp, per_req, ts = await run_level(sess, items, 16, "agg_prefill", {"label": f"conc={n}_8k"})
            await record(path, sp, per_req, ts)

    # ---------------- C. prefill length sweep ----------------
    if what in ("all", "len"):
        path = os.path.join(RESULTS, "agg_prefill_len.jsonl")
        open(path, "w").close()
        for L, n in ((1024, 16), (4096, 16), (8192, 16), (16384, 16), (32768, 16), (65536, 16), (131072, 8)):
            c = [byname[f"coding_{L}_{i}"] for i in range(16) if f"coding_{L}_{i}" in byname]
            h = [byname[f"chat_{L}_{i}"] for i in range(16) if f"chat_{L}_{i}" in byname]
            items = interleave(c, h)[:n]
            sp, per_req, ts = await run_level(sess, items, 16, "agg_prefill_len", {"label": f"conc={n}_L={L}", "target": L})
            await record(path, sp, per_req, ts)

    await sess.close()


if __name__ == "__main__":
    asyncio.run(main())