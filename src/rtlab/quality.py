"""Quality guardrails: replies to a fixed prompt set, scored by an LLM judge.

Latency work can quietly make answers worse: a smaller quantization, a shorter
system prompt, a capped reply. This module checks that, in three steps:

1. ``collect_answers`` sends every prompt in ``testset/judge_prompts_v1.txt``
   to llama-server (text only, no audio) with the config's system prompt, and
   records the reply plus LLM speed (prompt and generation tokens per second).
2. ``judge_single`` asks a stronger model to score each reply from 1 to 10.
   The prompt and the ``Rating: [[N]]`` parsing are ported from
   llm-cost-optimizer (``router/judge.py``), with one line added: the reply is
   spoken aloud.
3. ``judge_pairwise`` shows the judge two replies to the same prompt (A and B)
   and asks which is better, then asks again with the order swapped. LLM judges
   tend to favour whichever answer comes first; asking both ways cancels that.
   Pairwise is better than comparing two 1-10 averages when the question is
   "did this change make answers worse?".

The judge is any OpenAI-compatible endpoint (OpenRouter by default), set with
``JUDGE_API_KEY``, ``JUDGE_MODEL`` and optionally ``JUDGE_BASE_URL``. A judge
is not a human: llm-cost-optimizer found two LLM judges disagreeing on 37% of
labels. Read the lowest-scored replies yourself before believing a number.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from pathlib import Path

DEFAULT_JUDGE_URL = "https://openrouter.ai/api/v1"

JUDGE_PROMPT = """You are an impartial judge. Rate how well the RESPONSE answers the QUESTION.
The response comes from a voice assistant and is read aloud to the user.
Judge correctness first, then helpfulness and completeness. Do not reward length for its own sake.
{reference}
[QUESTION]
{question}

[RESPONSE]
{answer}

Give one short sentence of reasoning, then your rating on its own line in exactly this format:
Rating: [[N]]   where N is an integer from 1 (useless or wrong) to 10 (excellent)."""

PAIR_PROMPT = """You are an impartial judge. Two voice assistants answered the same QUESTION, and their responses are read aloud to the user.
Decide which response is better for the user. Judge correctness first, then helpfulness.
Do not reward length for its own sake, and do not let the order of the responses influence you.
{reference}
[QUESTION]
{question}

[RESPONSE 1]
{first}

[RESPONSE 2]
{second}

Give one short sentence of reasoning, then your verdict on its own line in exactly this format:
Verdict: [[1]] or [[2]] or [[TIE]]"""

REFERENCE_BLOCK = """A reference answer is included to help you check facts. The response does not need to match its wording or length.

[REFERENCE]
{reference}
"""

_RATING = re.compile(r"\[\[(\d+(?:\.\d+)?)\]\]")
_VERDICT = re.compile(r"\[\[\s*(1|2|TIE)\s*\]\]", re.IGNORECASE)


def parse_rating(text: str | None) -> float | None:
    """Pull the number out of 'Rating: [[7]]'. None if the judge broke format."""
    m = _RATING.search(text or "")
    if not m:
        return None
    return max(1.0, min(10.0, float(m.group(1))))


def parse_verdict(text: str | None) -> str | None:
    """'1', '2' or 'TIE' from 'Verdict: [[2]]'. None if the judge broke format."""
    m = _VERDICT.search(text or "")
    return m.group(1).upper() if m else None


def read_prompt_set(path: str | Path) -> list[dict]:
    """Lines of ``id | prompt`` or ``id | prompt | reference answer``; # comments ignored."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            raise ValueError(f"bad prompt line (need 'id | prompt'): {line!r}")
        rows.append({"id": parts[0], "prompt": parts[1], "reference": parts[2] if len(parts) > 2 and parts[2] else None})
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate prompt ids")
    return rows


def _read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _summary(values: list[float]) -> dict | None:
    from .stats import Summary

    return Summary.of(values).to_dict() if values else None


# --------------------------------------------------------------------- answers
async def collect_answers(args, meta: dict | None = None, llm=None) -> tuple[Path, dict]:
    """Ask llama-server every prompt once (temperature 0) and save the replies.

    The prompt cache is off so every prompt's processing speed is measured the
    same way. The reply that gets judged is the *spoken* text (after the
    speakable filter, if the config uses it), because that is what the user hears.
    """
    from .engine import STAIRCASE
    from .speakable import speakable
    from .stages.real import LlamaServerLLM

    config = STAIRCASE[args.config]
    prompts = read_prompt_set(args.prompts)
    llm = llm or LlamaServerLLM(base_url=args.llm_url, max_tokens=args.max_tokens, cache_prompt=False)

    def messages(p: str) -> list[dict]:
        return [{"role": "system", "content": config.system_prompt}, {"role": "user", "content": p}]

    async def ask(p: str) -> tuple[str, float | None, dict]:
        t0 = time.perf_counter()
        first = None
        text = ""
        async for piece in llm.stream(messages(p)):
            if first is None:
                first = (time.perf_counter() - t0) * 1000
            text += piece
        return text, first, dict(llm.last_timings or {})

    server_model = None
    try:
        server_model = ((await llm.model_info()).get("data") or [{}])[0].get("id")
    except Exception:  # noqa: BLE001
        pass

    for row in prompts[: args.warmup]:  # first requests pay one-time costs; not recorded
        await ask(row["prompt"])

    rows = []
    for i, row in enumerate(prompts):
        raw, ttft, tm = await ask(row["prompt"])
        spoken = speakable(raw) if config.speakable else raw.strip()
        rows.append({
            **row,
            "config": args.config,
            "llm_label": args.llm_label,
            "reply_raw": raw,
            "reply": spoken,
            "words": len(spoken.split()),
            "ttft_ms": round(ttft, 1) if ttft is not None else None,
            "prompt_n": tm.get("prompt_n"),
            "prompt_tok_per_s": tm.get("prompt_per_second"),
            "gen_n": tm.get("predicted_n"),
            "gen_tok_per_s": tm.get("predicted_per_second"),
            "hit_max_tokens": bool(tm.get("predicted_n") and tm["predicted_n"] >= args.max_tokens),
        })
        print(f"  {i + 1}/{len(prompts)} {row['id']}: {len(spoken.split())} words")
    await llm.aclose()

    out = Path(args.out)
    _write_jsonl(out, rows)

    def col(k):
        return [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]

    summary = {
        "n": len(rows),
        "config": args.config,
        "llm_label": args.llm_label,
        "server_model_id": server_model,
        "system_prompt_sha256": hashlib.sha256(config.system_prompt.encode()).hexdigest()[:16],
        "max_tokens": args.max_tokens,
        "prompt_set": {"path": str(args.prompts), "sha256": hashlib.sha256(Path(args.prompts).read_bytes()).hexdigest()[:16]},
        "words": _summary(col("words")),
        "ttft_ms": _summary(col("ttft_ms")),
        "prompt_tok_per_s": _summary(col("prompt_tok_per_s")),
        "gen_tok_per_s": _summary(col("gen_tok_per_s")),
        "hit_max_tokens": sum(r["hit_max_tokens"] for r in rows),
        "meta": meta or {},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out, summary


# ----------------------------------------------------------------------- judge
class JudgeClient:
    """Minimal OpenAI-compatible chat client (httpx), with retries."""

    def __init__(self, base_url: str, model: str, api_key: str | None, http=None, retries: int = 3, timeout_s: float = 120.0):
        import httpx

        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.retries = retries
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = http or httpx.Client(timeout=timeout_s, headers=headers)
        if http is not None and api_key:
            self.http.headers.update(headers)
        self.calls = 0

    @classmethod
    def from_env(cls, model: str | None = None, base_url: str | None = None) -> "JudgeClient":
        base_url = base_url or os.environ.get("JUDGE_BASE_URL") or DEFAULT_JUDGE_URL
        model = model or os.environ.get("JUDGE_MODEL")
        key = os.environ.get("JUDGE_API_KEY")
        if not model:
            raise SystemExit("Set JUDGE_MODEL (or pass --judge-model), e.g. $env:JUDGE_MODEL = \"openai/gpt-6-sol\"")
        local = any(h in base_url for h in ("127.0.0.1", "localhost"))
        if not key and not local:
            raise SystemExit("Set JUDGE_API_KEY first: $env:JUDGE_API_KEY = \"...\" (see .env.example)")
        return cls(base_url, model, key)

    def complete(self, prompt: str, max_tokens: int = 300) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0}
        for attempt in range(self.retries):
            try:
                r = self.http.post(self.url, json=body)
                r.raise_for_status()
                self.calls += 1
                return r.json()["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001 - rate limits, timeouts: back off and retry
                if attempt == self.retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  judge call failed ({e}); retrying in {wait}s")
                time.sleep(wait)
        return ""


def _ref_block(row: dict) -> str:
    return REFERENCE_BLOCK.format(reference=row["reference"]) if row.get("reference") else ""


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")


def bootstrap_mean_ci(values: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def judge_single(client: JudgeClient, answers_path: str | Path, out: str | Path | None = None,
                 limit: int | None = None, meta: dict | None = None) -> tuple[Path, dict]:
    """Score each reply 1-10. Re-running reuses scores already saved for the
    same prompt, reply and judge, so an interrupted run doesn't pay twice."""
    answers_path = Path(answers_path)
    rows = _read_jsonl(answers_path)[:limit]
    out = Path(out) if out else answers_path.with_name(answers_path.stem + f".judged-{_slug(client.model)}.jsonl")
    done = {}
    if out.exists():
        done = {(r["id"], r["reply"]): r for r in _read_jsonl(out) if r.get("judge_model") == client.model}

    judged = []
    for i, row in enumerate(rows):
        prev = done.get((row["id"], row["reply"]))
        if prev is not None:
            judged.append(prev)
            continue
        text = client.complete(JUDGE_PROMPT.format(reference=_ref_block(row), question=row["prompt"], answer=row["reply"]))
        judged.append({"id": row["id"], "prompt": row["prompt"], "reply": row["reply"], "words": row.get("words"),
                       "score": parse_rating(text), "judge_model": client.model, "judge_text": text})
        print(f"  {i + 1}/{len(rows)} {row['id']}: {judged[-1]['score']}")
        _write_jsonl(out, judged)  # saved after every call, so Ctrl+C loses nothing
    _write_jsonl(out, judged)

    scores = [r["score"] for r in judged if r["score"] is not None]
    lowest = sorted((r for r in judged if r["score"] is not None), key=lambda r: r["score"])[:5]
    summary = {
        "answers": str(answers_path),
        "judge_model": client.model,
        "scored": len(scores),
        "unparsed": len(judged) - len(scores),
        "mean": statistics.fmean(scores) if scores else float("nan"),
        "median": statistics.median(scores) if scores else float("nan"),
        "mean_ci95": list(bootstrap_mean_ci(scores)) if len(scores) >= 2 else None,
        "pct_8_plus": 100 * sum(s >= 8 for s in scores) / len(scores) if scores else 0.0,
        "pct_5_or_less": 100 * sum(s <= 5 for s in scores) / len(scores) if scores else 0.0,
        "mean_words": statistics.fmean([r["words"] for r in judged if r.get("words") is not None]) if judged else None,
        "lowest": [{"id": r["id"], "score": r["score"], "prompt": r["prompt"]} for r in lowest],
        "meta": meta or {},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out, summary


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test: if A and B were equally good, how likely is a
    split at least this uneven? Ties are left out. Small p (< 0.05) = a real difference."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def combine_orders(first_order: str | None, swapped_order: str | None) -> tuple[str, bool]:
    """Turn the two verdicts into one result: 'A', 'B' or 'tie', plus whether
    the judge was consistent. ``first_order`` showed A as response 1;
    ``swapped_order`` showed B as response 1."""
    to_label = {"1": "A", "2": "B", "TIE": "tie", None: None}
    v1 = to_label[first_order]
    v2 = {"1": "B", "2": "A", "TIE": "tie", None: None}[swapped_order]
    score = sum({"A": 1, "B": -1, "tie": 0, None: 0}[v] for v in (v1, v2))
    result = "A" if score > 0 else "B" if score < 0 else "tie"
    return result, (v1 is not None and v1 == v2)


def judge_pairwise(client: JudgeClient, a_path: str | Path, b_path: str | Path, out: str | Path | None = None,
                   limit: int | None = None, meta: dict | None = None) -> tuple[Path, dict]:
    a_rows = {r["id"]: r for r in _read_jsonl(a_path)}
    b_rows = {r["id"]: r for r in _read_jsonl(b_path)}
    ids = [i for i in a_rows if i in b_rows and a_rows[i]["prompt"] == b_rows[i]["prompt"]][:limit]
    if not ids:
        raise SystemExit("the two answer files have no prompts in common")
    a_label = f"{Path(a_path).stem}"
    b_label = f"{Path(b_path).stem}"
    out = Path(out) if out else Path(b_path).with_name(f"pair_{a_label}_vs_{b_label}.judged-{_slug(client.model)}.jsonl")

    results = []
    for n, i in enumerate(ids):
        a, b = a_rows[i], b_rows[i]
        ref = _ref_block(a)
        t1 = client.complete(PAIR_PROMPT.format(reference=ref, question=a["prompt"], first=a["reply"], second=b["reply"]))
        t2 = client.complete(PAIR_PROMPT.format(reference=ref, question=a["prompt"], first=b["reply"], second=a["reply"]))
        result, consistent = combine_orders(parse_verdict(t1), parse_verdict(t2))
        results.append({"id": i, "prompt": a["prompt"], "a": a["reply"], "b": b["reply"], "a_words": a.get("words"), "b_words": b.get("words"),
                        "result": result, "consistent": consistent, "judge_model": client.model, "judge_a_first": t1, "judge_b_first": t2})
        print(f"  {n + 1}/{len(ids)} {i}: {result}{'' if consistent else ' (orders disagreed)'}")
    _write_jsonl(out, results)

    a_w = sum(r["result"] == "A" for r in results)
    b_w = sum(r["result"] == "B" for r in results)
    ties = len(results) - a_w - b_w
    p = sign_test_p(a_w, b_w)
    if p < 0.05:
        verdict = f"{'B' if b_w > a_w else 'A'} is better (sign test p = {p:.3f})"
    else:
        verdict = f"no clear difference (sign test p = {p:.2f}; A won {a_w}, B won {b_w})"
    summary = {
        "a": str(a_path), "b": str(b_path), "a_label": a_label, "b_label": b_label,
        "judge_model": client.model, "prompts": len(results),
        "a_wins": a_w, "b_wins": b_w, "ties": ties,
        "b_win_or_tie_pct": 100 * (b_w + ties) / len(results),
        "order_consistent_pct": 100 * sum(r["consistent"] for r in results) / len(results),
        "sign_test_p": p, "verdict": verdict,
        "meta": meta or {},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out, summary
