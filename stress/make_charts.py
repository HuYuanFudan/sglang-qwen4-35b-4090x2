#!/usr/bin/env python3
"""Generate PNG charts for REPORT.md from stress/results (run with system python3.11 + matplotlib)."""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "charts")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# ---------- 1. single-stream prefill curve ----------
rows = [json.loads(l) for l in open(os.path.join(RES, "single_prefill_curve.jsonl"))]
from collections import defaultdict
g = defaultdict(list)
for r in rows:
    g[(r["scenario"], r["target"])].append(r)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for sc, c in (("coding", "tab:blue"), ("chat", "tab:orange")):
    xs, ys = [], []
    for L in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
        v = g[(sc, L)]
        xs.append(st.median(x["prompt_tokens"] for x in v))
        ys.append(st.median(x["prefill_tps"] for x in v))
    ax.plot(xs, [y / 1000 for y in ys], "o-", color=c, label=sc)
ax.set_xscale("log")
ax.set_xlabel("prompt tokens (real coding / ShareGPT chat prompt)")
ax.set_ylabel("single-stream prefill, K tok/s (TTFT-based)")
ax.set_title("Single-stream prefill throughput (conc=1, /flush_cache before each)")
ax.axhline(15.3, color="gray", ls="--", lw=1)
ax.text(560, 15.45, "~15.3K plateau", color="gray", fontsize=8)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "single_prefill_curve.png"))
plt.close(fig)

# ---------- 2. aggregate decode scaling ----------
agg = [json.loads(l)["summary"] for l in open(os.path.join(RES, "agg_decode.jsonl"))]
concs = [int(s["label"].split("=")[1]) for s in agg]
# steady slopes recomputed from ts (running==peak)
steady = []
for s in agg:
    n = int(s["label"].split("=")[1])
    ts = json.load(open(os.path.join(RES, f"ts_agg_decode_conc={n}.json")))
    peak = max(r[4] for r in ts)
    tt = ss = dt = 0.0
    for a, b in zip(ts, ts[1:]):
        if a[4] == peak and b[4] == peak and b[0] > a[0]:
            tt += b[2] - a[2]
            ss += b[3] - a[3]
            dt += b[0] - a[0]
    steady.append(tt / dt if dt else 0)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax = axes[0]
ax.plot(concs, steady, "o-", color="tab:green")
for x, y in zip(concs, steady):
    ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6), fontsize=8, ha="center")
ax.axvline(16, color="red", ls="--", lw=1)
ax.text(16.5, 300, "running capped at 16\n(mamba state cache)", color="red", fontsize=8)
ax.set_xlabel("concurrent requests (conc)")
ax.set_ylabel("aggregate decode tok/s (steady slope)")
ax.set_title("Aggregate decode throughput vs concurrency\n(real short prompts, max_tokens=512, ignore_eos)")
ax.set_ylim(0, 1700)
ax2 = axes[1]
per_stream = [y / min(c, 16) for c, y in zip(concs, steady)]
ax2.plot(concs, per_stream, "s-", color="tab:purple", label="per-stream decode tok/s")
ax2.set_xlabel("concurrent requests (conc)")
ax2.set_ylabel("per-stream decode tok/s")
ax2.set_title("Per-stream decode speed vs concurrency\n(fair-share of ~1.4K tok/s aggregate)")
ax2.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "agg_decode_scaling.png"))
plt.close(fig)

# ---------- 3. aggregate prefill ----------
pref = [json.loads(l)["summary"] for l in open(os.path.join(RES, "agg_prefill.jsonl"))]
pconc = [int(s["label"].split("_")[0].split("=")[1]) for s in pref]
ptps = [s["agg_prefill_tps"] / 1000 for s in pref]
plen = [json.loads(l)["summary"] for l in open(os.path.join(RES, "agg_prefill_len.jsonl"))]
labs = [s["label"] for s in plen]
lx = [1024, 4096, 8192, 16384, 32768, 65536, 131072]
ltps = [s["agg_prefill_tps"] / 1000 for s in plen]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax = axes[0]
ax.plot(pconc, ptps, "o-", color="tab:red")
ax.axhline(15.3, color="gray", ls="--", lw=1)
ax.set_xlabel("concurrent prefills")
ax.set_ylabel("aggregate prefill K tok/s (wall)")
ax.set_title("Aggregate prefill vs concurrency\n(~8K-token real prompts, output 16)")
ax.set_ylim(0, 18)
ax = axes[1]
ax.plot(lx[:6], ltps[:6], "o-", color="tab:blue", label="conc=16")
ax.plot([lx[6]], [ltps[6]], "D", color="tab:orange", label="conc=8 (128K prompt)")
ax.axhline(15.3, color="gray", ls="--", lw=1)
ax.set_xscale("log")
ax.set_ylim(0, 18)
ax.set_xlabel("prompt length (tokens)")
ax.set_ylabel("aggregate prefill K tok/s (wall)")
ax.set_title("Aggregate prefill vs prompt length")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "agg_prefill.png"))
plt.close(fig)

# ---------- 4. mixed burst timeline: D16_P16_8k ----------
ts = json.load(open(os.path.join(RES, "ts_mixed_burst_D16_P16_8k.json")))
rows = ts["rows"]
# 0.5 s rolling window so chunk-granular prefill dumps are readable
W = 5
t, pre, dec = [], [], []
for i in range(W, len(rows)):
    a, b = rows[i - W], rows[i]
    dt = b[0] - a[0]
    if dt <= 0:
        continue
    t.append(b[0])
    pre.append((b[1] - a[1]) / dt / 1000)
    dec.append((b[2] - a[2]) / dt)
fig, ax = plt.subplots(figsize=(8.4, 4.0))
ax.plot(t, pre, color="tab:red", lw=1.6, label="prefill K tok/s (0.5s window)")
ax.set_xlabel("time since launch (s)")
ax.set_ylabel("prefill K tok/s", color="tab:red")
ax.set_ylim(0, 32)
ax2 = ax.twinx()
ax2.plot(t, dec, color="tab:green", lw=1.6, label="decode tok/s (0.5s window)")
ax2.set_ylabel("decode tok/s", color="tab:green")
ax2.set_ylim(0, 2000)
ax2.grid(False)
ax.axvline(ts["t_inj"], color="black", ls=":", lw=1.2)
ax.text(ts["t_inj"] + 0.2, 20, "16×8K prefills injected\n→ queued, zero progress", fontsize=8)
ax.axvline(ts["t_pf_done"], color="purple", ls=":", lw=1.2)
ax.text(ts["t_pf_done"] + 0.2, 20, "prefills done", fontsize=8, color="purple")
ax.set_title("Burst overlap: D=16 steady decodes + inject P=16×8K prefills (0.1s sampled)\n"
             "decode full rate until a slot frees; then prefill-first starves decode")
lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
ax.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "mixed_burst_timeline.png"))
plt.close(fig)

# ---------- 5. mixed closed-loop summary ----------
loop = [json.loads(l)["summary"] for l in open(os.path.join(RES, "mixed_closed_loop.jsonl"))]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
labs = [s["label"] for s in loop]
x = range(len(labs))
ax.bar([i - 0.18 for i in x], [s["prefill_tps"] / 1000 for s in loop], width=0.36, color="tab:red", label="prefill K tok/s (left axis)")
ax.set_ylabel("prefill K tok/s")
ax.set_ylim(0, 18)
ax2 = ax.twinx()
ax2.bar([i + 0.18 for i in x], [s["decode_tps"] for s in loop], width=0.36, color="tab:green", label="decode tok/s (right axis)")
ax2.set_ylabel("decode tok/s")
ax2.set_ylim(0, 1700)
ax2.grid(False)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{l}\n(G long-output clients, L long-prefill clients)" for l in labs], fontsize=8)
ax.set_title("Sustained mixed closed-loop: prefill monopolises, decode collapses\n"
             "(pure max: prefill 15.4K tok/s, decode 1.4K tok/s)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "mixed_closed_loop.png"))
plt.close(fig)

print("charts written to", OUT)
for f in sorted(os.listdir(OUT)):
    print(" ", f, os.path.getsize(os.path.join(OUT, f)))