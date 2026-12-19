#!/usr/bin/env python3
"""Mixed prefill+decode coexistence tests.

M1  burst overlap: D steady decode streams (short real prompts, 1024/2048 out) are
    running; after `delay` seconds a burst of P prefill requests (8k/16k real prompts,
    16 out) is injected.  0.1s /metrics sampling gives decode tok/s, step/s, accept and
    prefill tok/s before / during / after the burst.
M2  sustained closed loop: G "generation" clients (short real prompt, 512 out) and
    L "long-prefill" clients (4k..32k real prompt, 32 out) loop for `dur` seconds.
    Measured over [start+warm, end]: concurrent prefill tok/s, decode tok/s, step/s,
    accept, request rate, per-type latency.
"""
import asyncio
import json
import os
import random
import statistics
import sys
import time

import bench

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
RESULTS = os.path.join(HERE, "results")
SRV_LOG = "/tmp/srv_final.log"


def load():
    coding = json.load(open(os.path.join(CORPUS, "coding.json")))
    chat = json.load(open(os.path.join(CORPUS, "chat.json")))
    pool = json.load(open(os.path.join(CORPUS, "decode_pool.json")))
    gen = json.load(open(os.path.join(CORPUS, "gen_pool.json")))
    dec_pool = []
    for cat in ("coding", "chat", "reasoning"):
        dec_pool += pool[cat]
    byname = {p["name"]: p for p in coding + chat}
    # long-prompt pool for mixed closed-loop: 4k..32k, distinct, shuffled
    long_pool = [p for p in coding + chat if p["target"] in (4096, 8192, 16384, 32768)]
    random.Random(777).shuffle(long_pool)
    return coding, chat, dec_pool, gen, byname, long_pool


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
            if "POST " not in line or "/flush_cache" in line:
                continue
            if "/v1/chat/completions" in line:
                chat += 1
            elif "/generate" in line:
                gen += 1
            else:
                other += 1
        return {"chat": chat, "generate": gen, "other": other}


def pts_of(snaps):
    return [(t, m) for t, m in snaps if isinstance(m, dict) and "err" not in m]


def slope_win(pts, t0, t1, key):
    tot = 0.0
    dt = 0.0
    for (ta, ma), (tb, mb) in zip(pts, pts[1:]):
        if ta >= t0 and tb <= t1:
            d = mb.get(key, 0) - ma.get(key, 0)
            dtt = tb - ta
            if dtt > 0 and d >= 0:
                tot += d
                dt += dtt
    return (tot / dt if dt > 0 else None), dt


def pctl(v, p):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return v[min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))]


async def wait_idle(sess, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = await bench.fetch_metrics(sess)
        if m["running"] == 0 and m["queue"] == 0:
            return True
        await asyncio.sleep(0.2)
    return False


async def run_burst(sess, dec_items, pf_items, label, D, P, delay=2.5, dec_max_tokens=1024,
                    pf_max_tokens=16):
    await bench.flush_cache(sess)
    await wait_idle(sess)
    lw = LogWatch()
    samp = bench.Sampler(sess, 0.1)
    samp.start()
    t_launch = time.perf_counter()
    dtasks = [asyncio.create_task(bench.chat_stream(sess, it["messages"], max_tokens=dec_max_tokens,
                                                    ignore_eos=True, meta={"name": it["cid"]}))
              for it in dec_items[:D]]
    # inject after `delay`
    now = time.perf_counter()
    if t_launch + delay > now:
        await asyncio.sleep(t_launch + delay - now)
    t_inj = time.perf_counter()
    ptasks = [asyncio.create_task(bench.chat_stream(sess, it["messages"], max_tokens=pf_max_tokens,
                                                    ignore_eos=True, meta={"name": it["name"]}))
              for it in pf_items[:P]] if P else []
    pf_res = await asyncio.gather(*ptasks) if ptasks else []
    t_pf_done = time.perf_counter()
    dec_res = await asyncio.gather(*dtasks)
    t_dec_done = time.perf_counter()
    await asyncio.sleep(0.35)
    snaps = await samp.stop()
    cnt = lw.check()
    pts = pts_of(snaps)

    dec_ok = [r for r in dec_res if r.get("ok")]
    pf_ok = [r for r in pf_res if r.get("ok")]
    t_dec_prefilled = max((r["t0"] + r["ttft"] for r in dec_ok), default=t_launch)
    t_dec_first_done = min((r["t1"] for r in dec_ok), default=t_dec_done)

    def rates(a, b):
        d = {}
        d["decode_tps"], d["win"] = slope_win(pts, a, b, "decode_tokens")
        d["steps_hz"], _ = slope_win(pts, a, b, "decode_steps")
        d["prefill_tps"], _ = slope_win(pts, a, b, "prefill_tokens")
        if d["decode_tps"] is not None and d["steps_hz"]:
            d["accept"] = d["decode_tps"] / d["steps_hz"]
        return d

    if P:
        base = rates(t_dec_prefilled + 0.3, t_inj - 0.15)
        during = rates(t_inj + 0.12, min(t_pf_done, t_dec_first_done) - 0.08)
        during["pf_finished_before_dec_end"] = t_pf_done < t_dec_first_done
        during["t_pf_done"] = t_pf_done
        during["t_dec_first_done"] = t_dec_first_done
        after = rates(t_pf_done + 0.3, t_dec_first_done - 0.15) if t_dec_first_done > t_pf_done + 0.6 else {}
    else:
        base = rates(t_dec_prefilled + 0.3, t_dec_first_done - 0.3)
        during, after = {}, {}
    # overlap evidence inside during window
    overlap = {}
    if P and during.get("win"):
        nboth = npre = ndec = n = 0
        for (ta, ma), (tb, mb) in zip(pts, pts[1:]):
            if ta >= t_inj + 0.12 and tb <= t_pf_done - 0.08:
                dpre = mb.get("prefill_tokens", 0) - ma.get("prefill_tokens", 0)
                ddec = mb.get("decode_tokens", 0) - ma.get("decode_tokens", 0)
                n += 1
                npre += dpre > 0
                ndec += ddec > 0
                nboth += (dpre > 0 and ddec > 0)
        overlap = {"intervals": n, "with_prefill": npre, "with_decode": ndec, "both": nboth}
    sp = {
        "test": "mixed_burst", "label": label, "D": D, "P": P,
        "pf_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in pf_ok),
        "pf_ttft_p50": statistics.median([r["ttft"] for r in pf_ok]) if pf_ok else None,
        "pf_ttft_max": max([r["ttft"] for r in pf_ok], default=None),
        "pf_wall": (t_pf_done - t_inj) if P else None,
        "pf_agg_tps_wall": (sum(r.get("prompt_tokens", 0) for r in pf_ok) / (t_pf_done - t_inj)) if P and t_pf_done > t_inj else None,
        "dec_e2e_p50": statistics.median([r["e2e"] for r in dec_ok]) if dec_ok else None,
        "dec_ttft_max": max([r["ttft"] for r in dec_ok], default=None),
        "dec_max_tokens": dec_max_tokens,
        "base": base, "during": during, "after": after,
        "overlap": overlap,
        "dec_ok": len(dec_ok), "pf_ok": len(pf_ok),
        "log_chat": cnt["chat"], "log_foreign": cnt["generate"] + cnt["other"],
    }
    # compact ts
    t_ref = pts[0][0] if pts else t_launch
    ts = {"t_launch": round(t_launch - t_ref, 3), "t_inj": round(t_inj - t_ref, 3),
          "t_pf_done": round(t_pf_done - t_ref, 3), "t_dec_done": round(t_dec_done - t_ref, 3),
          "rows": [[round(t - t_ref, 3), round(m.get("prefill_tokens", 0)), round(m.get("decode_tokens", 0)),
                    round(m.get("decode_steps", 0)), m.get("running", 0), m.get("queue", 0)]
                   for t, m in pts]}
    json.dump(ts, open(os.path.join(RESULTS, f"ts_mixed_burst_{label}.json"), "w"))
    return sp, dec_res, pf_res


async def run_closed_loop(sess, pool_g, pool_l, G, L, dur=60.0, warm=5.0, dec_max_tokens=512,
                          l_max_tokens=32, label=None):
    label = label or f"G{G}_L{L}"
    await bench.flush_cache(sess)
    await wait_idle(sess)
    lw = LogWatch()
    samp = bench.Sampler(sess, 0.1)
    samp.start()
    m0 = await bench.fetch_metrics(sess)
    t_start = time.perf_counter()
    t_end = t_start + dur
    res_g, res_l = [], []

    async def g_client(i):
        k = i
        while time.perf_counter() < t_end:
            it = pool_g[k % len(pool_g)]
            k += max(1, G)
            r = await bench.chat_stream(sess, it["messages"], max_tokens=dec_max_tokens, ignore_eos=True,
                                        meta={"name": it["cid"]})
            r["kind"] = "G"
            r["finished_before_end"] = time.perf_counter() <= t_end
            res_g.append(r)

    async def l_client(i):
        k = i
        while time.perf_counter() < t_end:
            it = pool_l[k % len(pool_l)]
            k += max(1, L)
            r = await bench.chat_stream(sess, it["messages"], max_tokens=l_max_tokens, ignore_eos=True,
                                        meta={"name": it["name"]})
            r["kind"] = "L"
            r["finished_before_end"] = time.perf_counter() <= t_end
            res_l.append(r)

    tasks = [asyncio.create_task(g_client(i)) for i in range(G)] + \
            [asyncio.create_task(l_client(i)) for i in range(L)]
    await asyncio.gather(*tasks)
    t_all = time.perf_counter()
    await asyncio.sleep(0.35)
    snaps = await samp.stop()
    m1 = await bench.fetch_metrics(sess)
    cnt = lw.check()
    pts = pts_of(snaps)
    a, b = t_start + warm, t_end

    def rw(key):
        return slope_win(pts, a, b, key)

    d_tps, win = rw("decode_tokens")
    s_hz, _ = rw("decode_steps")
    p_tps, _ = rw("prefill_tokens")
    p_cache, _ = rw("prefill_cache_tokens")
    run_vals = [m.get("running", 0) for t, m in pts if a <= t <= b]
    q_vals = [m.get("queue", 0) for t, m in pts if a <= t <= b]
    # request rate from metric counter inside the measurement window
    wpts = [m for t, m in pts if a <= t <= b]
    if len(wpts) >= 2 and wpts[-1].get("requests_total", 0) >= wpts[0].get("requests_total", 0):
        t_a = next(t for t, m in pts if a <= t <= b)
        t_b = [t for t, m in pts if a <= t <= b][-1]
        req_rate = (wpts[-1]["requests_total"] - wpts[0]["requests_total"]) / (t_b - t_a) if t_b > t_a else None
    else:
        req_rate = None
    g_ok = [r for r in res_g if r.get("ok")]
    l_ok = [r for r in res_l if r.get("ok")]
    in_win_g = [r for r in g_ok if r["t0"] <= b]
    in_win_l = [r for r in l_ok if r["t0"] <= b]
    sp = {
        "test": "mixed_closed_loop", "label": label, "G": G, "L": L, "dur": dur, "warm": warm,
        "win_s": win,
        "prefill_tps": p_tps, "prefill_cache_tps": p_cache,
        "decode_tps": d_tps, "steps_hz": s_hz,
        "accept": (d_tps / s_hz) if d_tps and s_hz else None,
        "running_mean": statistics.mean(run_vals) if run_vals else None,
        "running_max": max(run_vals, default=None),
        "queue_mean": statistics.mean(q_vals) if q_vals else None,
        "queue_max": max(q_vals, default=None),
        "metrics_d_prefill": m1["prefill_tokens"] - m0["prefill_tokens"],
        "metrics_d_cache_hit": (m1["eff_device_hit"] - m0["eff_device_hit"]) + (m1["eff_host_hit"] - m0["eff_host_hit"]),
        "metrics_d_decode": m1["decode_tokens"] - m0["decode_tokens"],
        "metrics_d_steps": m1["decode_steps"] - m0["decode_steps"],
        "requests_total_rate": req_rate,
        "n_G": len(g_ok), "n_L": len(l_ok),
        "G_prompt_tokens_med": statistics.median([r.get("prompt_tokens", 0) for r in g_ok]) if g_ok else None,
        "G_completion_tokens": sum(r.get("completion_tokens", 0) for r in g_ok),
        "G_ttft_p50": statistics.median([r["ttft"] for r in g_ok]) if g_ok else None,
        "G_ttft_p90": pctl([r["ttft"] for r in g_ok], 0.9),
        "G_e2e_p50": statistics.median([r["e2e"] for r in g_ok]) if g_ok else None,
        "G_decode_tps_p50": statistics.median([r["decode_tps"] for r in g_ok if r.get("decode_tps")]) if g_ok else None,
        "L_prompt_tokens_sum": sum(r.get("prompt_tokens", 0) for r in l_ok),
        "L_prompt_tokens_med": statistics.median([r.get("prompt_tokens", 0) for r in l_ok]) if l_ok else None,
        "L_ttft_p50": statistics.median([r["ttft"] for r in l_ok]) if l_ok else None,
        "L_ttft_p90": pctl([r["ttft"] for r in l_ok], 0.9),
        "L_ttft_max": max([r["ttft"] for r in l_ok], default=None),
        "L_e2e_p50": statistics.median([r["e2e"] for r in l_ok]) if l_ok else None,
        "log_chat": cnt["chat"], "log_foreign": cnt["generate"] + cnt["other"],
        "errs": [r.get("err") for r in res_g + res_l if not r.get("ok")][:5],
    }
    t_ref = pts[0][0] if pts else t_start
    ts = {"t_start": round(t_start - t_ref, 3), "t_end": round(t_end - t_ref, 3),
          "rows": [[round(t - t_ref, 3), round(m.get("prefill_tokens", 0)), round(m.get("decode_tokens", 0)),
                    round(m.get("decode_steps", 0)), m.get("running", 0), m.get("queue", 0)]
                   for t, m in pts]}
    json.dump(ts, open(os.path.join(RESULTS, f"ts_mixed_loop_{label}.json"), "w"))
    return sp, res_g, res_l


def fmt(d, k, f="{:.0f}"):
    v = d.get(k) if isinstance(d, dict) else None
    return f.format(v) if v is not None else "-"


async def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    coding, chat, dec_pool, gen_pool, byname, long_pool = load()
    os.makedirs(RESULTS, exist_ok=True)
    sess = await bench.make_session(limit=64)

    if what in ("all", "burst"):
        path = os.path.join(RESULTS, "mixed_burst.jsonl")
        open(path, "w").close()
        c8 = [byname[f"coding_8192_{i}"] for i in range(32)]
        h8 = [byname[f"chat_8192_{i}"] for i in range(32)]
        pool8 = []
        for i in range(32):
            pool8 += [c8[i], h8[i]]
        c16 = [byname[f"coding_16384_{i}"] for i in range(16)]
        h16 = [byname[f"chat_16384_{i}"] for i in range(16)]
        pool16 = []
        for i in range(16):
            pool16 += [c16[i], h16[i]]
        pool32 = []
        for i in range(16):
            pool32 += [byname[f"coding_32768_{i}"], byname[f"chat_32768_{i}"]]
        # decode prompts for burst: distinct gen_pool items
        combos = [
            ("base_D16_P0", 16, 0, pool8, 1536),
            ("D16_P1_8k", 16, 1, pool8, 1536),
            ("D16_P4_32k", 16, 4, pool32, 1536),
            ("D16_P16_8k", 16, 16, pool8, 1536),
            ("D8_P16_8k", 8, 16, pool8, 1536),
            ("D16_P16_16k", 16, 16, pool16, 3072),
        ]
        for label, D, P, pfpool, dmt in combos:
            sp, dec_res, pf_res = await run_burst(sess, gen_pool, pfpool, label, D, P, dec_max_tokens=dmt)
            with open(path, "a") as f:
                f.write(json.dumps({"summary": sp}, ensure_ascii=False) + "\n")
            b, du, af = sp["base"], sp["during"], sp["after"]
            print(f"[burst] {label:14s} base: {fmt(b,'decode_tps')} tok/s {fmt(b,'steps_hz')}/s acc={fmt(b,'accept','{:.2f}')} | "
                  f"during: dec {fmt(du,'decode_tps')} tok/s {fmt(du,'steps_hz')}/s acc={fmt(du,'accept','{:.2f}')} "
                  f"prefill {fmt(du,'prefill_tps')} tok/s ({fmt(du,'win','{:.1f}')}s) | after: {fmt(af,'decode_tps')} | "
                  f"pf ttft p50={sp['pf_ttft_p50'] or 0:.2f} max={sp['pf_ttft_max'] or 0:.2f}s agg={sp['pf_agg_tps_wall'] or 0:.0f} tok/s "
                  f"overlap={sp['overlap']} foreign={sp['log_foreign']} chat={sp['log_chat']}", flush=True)

    if what in ("all", "loop"):
        path = os.path.join(RESULTS, "mixed_closed_loop.jsonl")
        open(path, "w").close()
        for G, L, dur in ((8, 8, 60.0), (12, 4, 45.0), (4, 12, 45.0)):
            sp, rg, rl = await run_closed_loop(sess, gen_pool, long_pool, G, L, dur=dur)
            with open(path, "a") as f:
                f.write(json.dumps({"summary": sp}, ensure_ascii=False) + "\n")
            print(f"[loop ] {sp['label']:6s} win={sp['win_s']:.1f}s prefill={sp['prefill_tps'] or 0:6.0f} tok/s "
                  f"decode={sp['decode_tps'] or 0:5.0f} tok/s steps={sp['steps_hz'] or 0:4.1f}/s acc={sp['accept'] or 0:.2f} "
                  f"req/s={sp['requests_total_rate'] or 0:.2f} running={sp['running_mean'] or 0:.1f} q_max={sp['queue_max']} "
                  f"nG={sp['n_G']} nL={sp['n_L']} G_ttft={sp['G_ttft_p50'] or 0:.2f}s G_e2e={sp['G_e2e_p50'] or 0:.1f}s "
                  f"L_ttft p50={sp['L_ttft_p50'] or 0:.1f} p90={sp['L_ttft_p90'] or 0:.1f}s "
                  f"foreign={sp['log_foreign']} chat={sp['log_chat']}", flush=True)

    await sess.close()


if __name__ == "__main__":
    asyncio.run(main())