#!/usr/bin/env python3
"""Shared helpers for the Qwen4-35B-A3B SGLang stress tests.

All client traffic goes through the OpenAI-compatible /v1/chat/completions
endpoint (realistic serving path), with /metrics scraped at high frequency for
server-side ground truth (prefill tokens, decode tokens, decode steps, queue).
"""
import asyncio
import json
import os
import statistics
import time

import aiohttp

BASE = os.environ.get("BENCH_BASE", "http://127.0.0.1:30000")
MODEL = "Qwen4-35B-A3B-NVFP4"


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def parse_metrics(text: str) -> dict:
    """Parse the SGLang /metrics text into a flat dict of the values we use."""
    raw = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            head, val = line.rsplit(" ", 1)
            val = float(val)
        except ValueError:
            continue
        if not head.startswith("sglang:"):
            continue
        name = head.split("{", 1)[0][len("sglang:"):]
        labels = head[len("sglang:") + len(name):]
        raw.setdefault(name, []).append((labels, val))

    def pick(name, must=(), exclude=()):
        """sum values whose label string matches must / not exclude"""
        tot = 0.0
        for labels, v in raw.get(name, []):
            if all(m in labels for m in must) and not any(e in labels for e in exclude):
                tot += v
        return tot

    def first(name, must=()):
        for labels, v in raw.get(name, []):
            if all(m in labels for m in must):
                return v
        return 0.0

    # scheduler-side counters appear once per TP rank -> keep tp_rank="0" only
    tp0 = ('tp_rank="0"',)
    out = {
        "prefill_tokens": sum(v for l, v in raw.get("realtime_tokens_total", []) if 'mode="prefill_compute"' in l and 'tp_rank="0"' in l),
        "prefill_cache_tokens": sum(v for l, v in raw.get("realtime_tokens_total", []) if 'mode="prefill_cache"' in l and 'tp_rank="0"' in l),
        "decode_tokens": sum(v for l, v in raw.get("realtime_tokens_total", []) if 'mode="decode"' in l and 'tp_rank="0"' in l),
        "decode_steps": pick("cuda_graph_passes_total", must=('mode="decode_cuda_graph"',), exclude=('tp_rank="1"',)),
        "prefill_passes": pick("cuda_graph_passes_total", must=('mode="prefill_none"',), exclude=('tp_rank="1"',))
                         + pick("cuda_graph_passes_total", must=('mode="prefill_cuda_graph"',), exclude=('tp_rank="1"',)),
        "running": first("num_running_reqs"),
        "queue": first("num_queue_reqs"),
        "kv_used": first("kv_used_tokens"),
        "token_usage": first("token_usage"),
        "gen_throughput": first("gen_throughput"),
        "prompt_tokens_total": pick("prompt_tokens_total"),
        "generation_tokens_total": pick("generation_tokens_total"),
        "requests_total": pick("num_requests_total"),
        "ttft_sum": pick("time_to_first_token_seconds_sum"),
        "ttft_count": pick("time_to_first_token_seconds_count"),
        "e2e_sum": pick("e2e_request_latency_seconds_sum"),
        "e2e_count": pick("e2e_request_latency_seconds_count"),
        "queue_time_sum": pick("queue_time_seconds_sum", exclude=('tp_rank="1"',)),
        "queue_time_count": pick("queue_time_seconds_count", exclude=('tp_rank="1"',)),
    }
    # prefill effective tokens by cache tier
    for mode in ("input", "device_hit", "host_hit", "storage_hit"):
        out[f"eff_{mode}"] = sum(v for l, v in raw.get("prefill_effective_tokens_total", []) if f'mode="{mode}"' in l and 'tp_rank="0"' in l)
    return out


async def fetch_metrics(session) -> dict:
    async with session.get(BASE + "/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
        txt = await r.text()
    return parse_metrics(txt)


async def flush_cache(session):
    async with session.post(BASE + "/flush_cache", data=b"", timeout=aiohttp.ClientTimeout(total=30)) as r:
        await r.read()
    return r.status


class Sampler:
    """Background /metrics sampler."""

    def __init__(self, session, interval=0.1):
        self.session = session
        self.interval = interval
        self.snaps = []  # list of (t, metrics_dict)
        self._task = None
        self._stop = None

    async def _run(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                m = await fetch_metrics(self.session)
                self.snaps.append((t, m))
            except Exception as e:
                self.snaps.append((t, {"err": str(e)}))
            dt = self.interval - (time.perf_counter() - t)
            if dt > 0:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=dt)
                except asyncio.TimeoutError:
                    pass

    def start(self):
        self._stop = asyncio.Event()
        self.snaps = []
        self._task = asyncio.create_task(self._run())

    async def stop(self):
        self._stop.set()
        try:
            await self._task
        except Exception:
            pass
        return self.snaps


def snapshot_row(t, m):
    return {"t": t, **{k: m.get(k) for k in (
        "prefill_tokens", "prefill_cache_tokens", "decode_tokens", "decode_steps",
        "prefill_passes", "running", "queue", "kv_used", "gen_throughput",
        "eff_input", "eff_device_hit", "eff_host_hit", "requests_total", "prompt_tokens_total",
        "generation_tokens_total")}}


def save_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# single chat completion request (streaming, measures TTFT & chunk cadence)
# ----------------------------------------------------------------------------
async def chat_stream(session, messages, max_tokens, ignore_eos=True, temperature=0.0,
                      timeout=1800, extra=None, meta=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    t0 = time.perf_counter()
    res = {"ok": False, "t0": t0, "max_tokens": max_tokens}
    if meta:
        res.update(meta)
    first = None
    last = None
    chunks = 0
    usage = None
    try:
        async with session.post(BASE + "/v1/chat/completions", json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            res["t_headers"] = time.perf_counter()
            if resp.status != 200:
                txt = await resp.text()
                res["err"] = f"HTTP {resp.status}: {txt[:300]}"
                res["t1"] = time.perf_counter()
                return res
            async for line in resp.content:
                if not line.startswith(b"data: "):
                    continue
                s = line[6:].strip()
                if s == b"[DONE]":
                    break
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                now = time.perf_counter()
                u = obj.get("usage")
                if u:
                    usage = u
                ch = obj.get("choices")
                if ch:
                    d = ch[0].get("delta") or {}
                    rc = d.get("reasoning_content")
                    ct = d.get("content")
                    if (rc or ct):
                        if first is None:
                            first = now
                        last = now
                        chunks += 1
        res["t1"] = time.perf_counter()
    except Exception as e:
        res["t1"] = time.perf_counter()
        res["err"] = f"{type(e).__name__}: {e}"[:300]
        return res

    res["ok"] = usage is not None and first is not None
    res["t_first"] = first or res["t1"]
    res["t_last"] = last or res["t1"]
    res["ttft"] = res["t_first"] - t0
    res["e2e"] = res["t1"] - t0
    res["chunks"] = chunks
    if usage:
        res["prompt_tokens"] = usage.get("prompt_tokens", 0)
        res["completion_tokens"] = usage.get("completion_tokens", 0)
        res["reasoning_tokens"] = usage.get("reasoning_tokens", 0)
        res["prompt_tokens_details"] = usage.get("prompt_tokens_details")
    if first and last and last > first and usage and usage.get("completion_tokens", 0) > 1:
        res["decode_tps"] = (usage["completion_tokens"] - 1) / (last - first)
        res["decode_dur"] = last - first
    return res


def make_connector(limit=64):
    return aiohttp.TCPConnector(limit=limit, force_close=False, ttl_dns_cache=3600)


async def make_session(limit=64):
    return aiohttp.ClientSession(
        connector=make_connector(limit),
        timeout=aiohttp.ClientTimeout(total=None),
        headers={"Connection": "keep-alive"},
    )


def summarize(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return {}
    n = len(vals)
    def q(p):
        return vals[min(n - 1, max(0, int(round((n - 1) * p))))]
    return {"n": n, "min": vals[0], "p50": statistics.median(vals), "p90": q(0.9), "max": vals[-1],
            "mean": statistics.mean(vals)}