#!/usr/bin/env python3
"""Build realistic prompt corpora (coding + chat) for the Qwen4-35B-A3B stress test.

Sources (all real text):
  - coding: real source files from sglang-Qwen4-35B-A3B-4090 (commit de92b56)
            + real bug-report issues fetched from GitHub sgl-project/sglang
  - chat:   real multi-turn human/LLM conversations from ShareGPT
            (anon8231489123/ShareGPT_Vicuna_unfiltered, first 40 MB of the cleaned split)

All prompts are rendered through the model's own Qwen4 chat encoding
(apply_chat_template tokenize=True) so token counts match what the server sees.
"""
import json
import os
import random
import sys

from transformers import AutoTokenizer

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODEL_DIR = os.path.join(REPO, "model", "Qwen4-35B-A3B-NVFP4")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
SHAREGPT = "/tmp/sharegpt_head.json"
ISSUES = "/tmp/gh_issues_bug.json"

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)


def ntok(messages):
    ids = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=False
    )
    return len(ids)


# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
def load_sharegpt():
    dec = json.JSONDecoder()
    s = open(SHAREGPT, encoding="utf-8", errors="ignore").read().lstrip()[1:]
    idx, entries = 0, []
    while True:
        while idx < len(s) and s[idx] in " \t\r\n,":
            idx += 1
        if idx >= len(s):
            break
        try:
            obj, idx = dec.raw_decode(s, idx)
        except Exception:
            break
        entries.append(obj)

    convs = []
    for e in entries:
        msgs, ok = [], True
        for t in e["conversations"]:
            f = t["from"]
            if f == "human":
                role = "user"
            elif f == "gpt":
                role = "assistant"
            else:
                ok = False
                break
            v = (t.get("value") or "").strip()
            if not v:
                ok = False
                break
            if msgs and msgs[-1]["role"] == role:
                ok = False
                break
            msgs.append({"role": role, "content": v})
        if not ok or not msgs or msgs[0]["role"] != "user":
            continue
        # trim to last user turn (the question we want the model to answer)
        while msgs and msgs[-1]["role"] != "user":
            msgs.pop()
        if not msgs:
            continue
        convs.append({"id": e.get("id", ""), "messages": msgs})
    return convs


def load_issues():
    d = json.load(open(ISSUES))
    out = []
    for x in d["items"]:
        body = x.get("body") or ""
        lines = []
        for ln in body.splitlines():
            st = ln.strip()
            if st.startswith("- [") or st.startswith("- [x]") or st.startswith("- [X]"):
                continue
            if st.lower().startswith("### checklist"):
                continue
            lines.append(ln)
        clean = "\n".join(lines).strip()
        clean = clean.replace("\r\n", "\n")
        if len(clean) < 80:
            continue
        title = x["title"].strip()
        text = f"[#{x['number']}] {title}\n\n{clean}"
        out.append({"number": x["number"], "title": title, "text": text})
    return out


def load_code_files():
    import glob

    base = os.path.join(REPO, "python/sglang/srt")
    files = []
    for p in glob.glob(base + "/**/*.py", recursive=True):
        try:
            sz = os.path.getsize(p)
            if sz < 12000 or sz > 400000:
                continue
            txt = open(p, encoding="utf-8", errors="ignore").read()
            if len(txt.strip()) < 4000:
                continue
            rel = os.path.relpath(p, REPO)
            files.append({"rel": rel, "text": txt, "chars": len(txt)})
        except Exception:
            pass
    files.sort(key=lambda x: x["rel"])
    # keep a diverse, deterministic subset (every 4th), mix of modules
    rng = random.Random(20261217)
    rng.shuffle(files)
    sel = files[:90]
    # rough token count (chars/4.6)
    for f in sel:
        f["tok_est"] = int(f["chars"] / 4.6)
    return sel


SYS_CODING = (
    "You are a senior software engineer working on the SGLang LLM serving framework "
    "(sgl-project/sglang, commit de92b56). You are given relevant source files from the "
    "repository and a developer issue. Read the code carefully and answer the developer's "
    "question precisely."
)

CODING_INTRO = "以下是 sgl-project/sglang（commit de92b56）中的相关源码文件：\n"
CODING_FOOTER = "\n请分析问题根因并给出具体、可执行的修复方案（必要时给出补丁代码）。"


def _coding_msgs(pool, issue_text):
    user = CODING_INTRO + "\n" + pool + "\n### 开发者的问题\n" + issue_text + CODING_FOOTER
    return [{"role": "system", "content": SYS_CODING}, {"role": "user", "content": user}]


def build_coding_prompt(i, target, files, issues):
    """Build one coding prompt with total chat tokens as close as possible to target."""
    rng = random.Random(1000003 * target + i)
    # issue: pick one whose text is short enough relative to target
    cand = [x for x in issues if len(x["text"]) < min(6000, max(600, target * 3))]
    if not cand:
        cand = issues
    issue = cand[(i * 7 + target) % len(cand)]

    # concatenated pool of source files, order rotated per prompt
    start = (i * 5 + target) % len(files)
    order = [files[(start + k) % len(files)] for k in range(len(files))]
    parts = []
    for f in order:
        parts.append(f"### 文件：{f['rel']}\n```python\n{f['text'].rstrip()}\n```\n")
    pool_full = "\n".join(parts)

    # rough char budget from target tokens
    ratio = 4.6
    n_est = int(max(200, target * ratio))
    # ensure pool long enough
    if len(pool_full) < n_est + 10000:
        pool_full = pool_full + "\n" + pool_full

    def count(nchar):
        cut = pool_full[:nchar]
        # cut at a line boundary
        nl = cut.rfind("\n")
        if nl > 0:
            cut = cut[:nl]
        # keep the markdown code fences balanced
        if cut.count("```") % 2 == 1:
            cut += "\n```"
        return ntok(_coding_msgs(cut, issue["text"])), cut

    lo, hi = 50, min(len(pool_full) - 2, int(n_est * 1.6))
    total, cut = count(lo)
    if total < target:
        # binary search largest nchar whose token count <= target
        for _ in range(28):
            mid = (lo + hi) // 2
            t, c = count(mid)
            if t <= target:
                lo, total, cut = mid, t, c
            else:
                hi = mid
    else:
        # tiny target: shrink further from the end of code block
        lo, hi = 0, lo
        for _ in range(28):
            mid = (lo + hi) // 2
            t, c = count(mid)
            if t <= target:
                lo, total, cut = mid, t, c
            else:
                hi = mid
    msgs = _coding_msgs(cut, issue["text"])
    return {"messages": msgs, "tokens": total, "issue": issue["number"]}


# ----------------------------------------------------------------------------
# Chat prompts
# ----------------------------------------------------------------------------
def conv_rounds(conv):
    """split into [(user, assistant), ...] full rounds + final user msg."""
    msgs = conv["messages"]
    rounds, i = [], 0
    while i + 1 < len(msgs) and msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
        rounds.append((msgs[i], msgs[i + 1]))
        i += 2
    tail = None
    if i < len(msgs) and msgs[i]["role"] == "user":
        tail = msgs[i]
    return rounds, tail


def build_chat_prompt(target, conv_info, used, rng):
    """Build a chat prompt of approximately `target` tokens from real ShareGPT conversations."""
    if target <= 2048:
        # pick an unused single conversation closest to target (within +-25%)
        best = None
        for ci in conv_info:
            if ci["id"] in used or ci["tail"] is None:
                continue
            diff = abs(ci["tokens"] - target)
            if diff <= 0.30 * target and (best is None or diff < best[0]):
                best = (diff, ci)
        if best is not None:
            ci = best[1]
            used.add(ci["id"])
            return ci["conv"]["messages"], ci["tokens"]

    # long targets (or fallback): stitch full real rounds from many conversations
    msgs = []
    pool = conv_info[:]
    rng.shuffle(pool)
    total = 0
    tail_msg = None
    idx = 0
    limit = target * 0.94
    while total < limit and idx < len(pool) * 3:
        ci = pool[idx % len(pool)]
        idx += 1
        rounds, tail = ci["rounds"], ci["tail"]
        if not rounds:
            continue
        added = 0
        for u, a in rounds:
            est = len(tok.encode(u["content"])) + len(tok.encode(a["content"])) + 24
            if total + est > limit:
                break
            msgs.append({"role": "user", "content": u["content"]})
            msgs.append({"role": "assistant", "content": a["content"]})
            total += est
            added += 1
        if added == len(rounds) and tail is not None:
            tail_msg = tail
        if total >= limit:
            break

    # final question: append a real user message (from tail_msg or from another conv)
    def append_final():
        nonlocal msgs
        if tail_msg is not None:
            final = {"role": "user", "content": tail_msg["content"]}
        else:
            # choose a real user question of moderate size
            cands = [ci for ci in conv_info if ci["tail"] is not None and 60 <= len(tok.encode(ci["tail"]["content"])) <= 400]
            c = cands[rng.randrange(len(cands))]
            final = {"role": "user", "content": c["tail"]["content"]}
        msgs = msgs + [final]

    if msgs and msgs[-1]["role"] == "user":
        pass
    else:
        append_final()
    total = ntok(msgs)
    # adjust: trim or extend the final user message text to land close to target
    for _ in range(12):
        if total <= target * 1.02 and total >= target * 0.97:
            break
        final_txt = msgs[-1]["content"]
        if total > target * 1.02:
            # trim final message proportionally (keep a minimum of 30 chars)
            over = total - target
            cut = max(30, len(final_txt) - int(over * 4.2))
            msgs[-1] = {"role": "user", "content": final_txt[:cut]}
        else:
            # extend by pulling in another full round before the final message
            ci = pool[rng.randrange(len(pool))]
            if ci["rounds"]:
                u, a = ci["rounds"][0]
                msgs = msgs[:-1] + [{"role": "user", "content": u["content"]},
                                    {"role": "assistant", "content": a["content"]}, msgs[-1]]
        total = ntok(msgs)
    if msgs[-1]["role"] != "user":
        msgs.append({"role": "user", "content": "请继续。"})
        total = ntok(msgs)
    return msgs, total


# ----------------------------------------------------------------------------
# Decode candidate pool (short context, varied asks)
# ----------------------------------------------------------------------------
def build_decode_pool(conv_info):
    """Short-context realistic prompts whose answers tend to be long (code / explanations)."""
    kw_code = ["write a python", "python function", "write a function", "implement", "def ", "javascript", "sql", "regex", "debug", "class ", "script", "program", "写一个", "代码", "函数", "编程", "正则"]
    kw_math = ["prove", "solve", "calculate", "probability", "integral", "derivative", "equation", "证明", "概率", "方程", "计算", "求解"]
    pool = {"coding": [], "chat": [], "reasoning": []}
    for ci in conv_info:
        if ci["tokens"] > 900 or ci["tail"] is None or ci["tokens"] < 150:
            continue
        q = ci["conv"]["messages"][0]["content"]
        ql = q.lower()
        if len(q) < 60:
            continue
        item = {"cid": ci["id"], "tokens": ci["tokens"], "messages": ci["conv"]["messages"]}
        if any(k in ql for k in kw_code) and len(pool["coding"]) < 24:
            pool["coding"].append(item)
        elif any(k in ql for k in kw_math) and len(pool["reasoning"]) < 12:
            pool["reasoning"].append(item)
        elif len(pool["chat"]) < 24 and len(q) >= 100:
            pool["chat"].append(item)
    return pool


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    convs = load_sharegpt()
    print("sharegpt convs (clean, ends-with-user):", len(convs), flush=True)
    issues = load_issues()
    print("issues:", len(issues), flush=True)
    files = load_code_files()
    print("code files:", len(files), "total chars", sum(f["chars"] for f in files), flush=True)

    # conversation metadata
    conv_info = []
    for c in convs:
        rounds, tail = conv_rounds(c)
        if not rounds and tail is None:
            continue
        t = ntok(c["messages"])
        if t < 60 or t > 40000:
            continue
        conv_info.append({"id": c["id"], "conv": c, "rounds": rounds, "tail": tail, "tokens": t})
    print("conv_info:", len(conv_info), flush=True)
    with open(os.path.join(OUT, "sharegpt_meta.json"), "w") as f:
        json.dump([{"id": x["id"], "tokens": x["tokens"], "rounds": len(x["rounds"]), "tail": x["tail"] is not None} for x in conv_info], f)

    sizes = sorted(x["tokens"] for x in conv_info)
    print("conv token p50/p90/p99/max:", sizes[len(sizes)//2], sizes[int(len(sizes)*0.9)], sizes[int(len(sizes)*0.99)], sizes[-1], flush=True)

    # ---------------- coding corpus ----------------
    plan_coding = {512: 6, 1024: 16, 2048: 16, 4096: 16, 8192: 32, 16384: 16, 32768: 16, 65536: 8, 131072: 4}
    coding = []
    if only in ("all", "coding"):
        for L, n in plan_coding.items():
            for i in range(n):
                p = build_coding_prompt(i, L, files, issues)
                p.update({"name": f"coding_{L}_{i}", "scenario": "coding", "target": L})
                coding.append(p)
                print(f"coding L={L} i={i} tokens={p['tokens']}", flush=True)
        json.dump(coding, open(os.path.join(OUT, "coding.json"), "w"), ensure_ascii=False)

    # ---------------- chat corpus ----------------
    plan_chat = {512: 16, 1024: 16, 2048: 16, 4096: 16, 8192: 32, 16384: 16, 32768: 16, 65536: 8, 131072: 4}
    chat = []
    if only in ("all", "chat"):
        for L, n in plan_chat.items():
            used = set()
            rng = random.Random(9000 + L)
            for i in range(n):
                msgs, total = build_chat_prompt(L, conv_info, used, rng)
                chat.append({"name": f"chat_{L}_{i}", "scenario": "chat", "target": L, "tokens": total, "messages": msgs})
                print(f"chat   L={L} i={i} tokens={total}", flush=True)
        json.dump(chat, open(os.path.join(OUT, "chat.json"), "w"), ensure_ascii=False)

    # ---------------- decode pool ----------------
    if only in ("all", "decode"):
        dp = build_decode_pool(conv_info)
        for k, v in dp.items():
            print("decode pool", k, len(v), flush=True)
        json.dump(dp, open(os.path.join(OUT, "decode_pool.json"), "w"), ensure_ascii=False)

    # summary
    for name, arr in (("coding", coding), ("chat", chat)):
        by = {}
        for p in arr:
            by.setdefault(p["target"], []).append(p["tokens"])
        for L in sorted(by):
            v = by[L]
            print(f"{name:7s} L={L:6d} n={len(v):2d} tokens min/med/max = {min(v)}/{sorted(v)[len(v)//2]}/{max(v)}")
    print("DONE")


if __name__ == "__main__":
    main()
