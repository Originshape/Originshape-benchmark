#!/usr/bin/env python
"""Benchmark several models on one set of cases, and rank them.

    uv run tools/bench.py --check                 which models would run, and which keys are missing
    uv run tools/bench.py                         every enabled model whose key is set, on examples/task7
    uv run tools/bench.py --models sarvam-105b,glm-5.4 --cases examples/task7/cases/case06
    uv run tools/bench.py --models oracle,dumb    the set-up end to end, no key needed
    uv run tools/bench.py --per-tier 2            two cases of each difficulty tier
    uv run tools/bench.py --difficulty hard,extreme --limit 4
    uv run tools/bench.py --difficulty extreme      each extreme part, described in full and as a brief
    uv run tools/bench.py --detail brief            only the briefs
    uv run tools/bench.py --report results/bench/<run>          the leaderboard again
    uv run tools/bench.py --report results/bench/<run> --reprice    ... at today's tools/prices.json
    uv run tools/bench.py --out results/bench/<run> --resume    finish a run that stopped

The models are the [[models]] of models.toml (harness/registry.py), and the
keys are read from the environment, then from .env. A model whose key is not
set is skipped, and the reason is printed. A model that reads no images
(images = false) is given only the cases that show none.

Which cases: --cases (default examples/task7), then --difficulty keeps the
named tiers (each T7 case.json has one: easy, medium, hard, extreme) and
--detail keeps full or brief cases, then --per-tier N keeps the first N of
each group, then --limit N keeps N in all, taken from the groups in turn
(easy, medium, hard, extreme, extreme brief, easy, ...) so that a small run
still spans them. Within a group, cases go in case order. A group is a tier,
with a case whose case.json says detail: brief in a group of its own: the
same part as a full case (its pair), described by its function, the
dimensions that matter and the standards and relations the rest follows from.

Each model is one harness/run.py process: the same episode, limits and
scoring as any other run. Its results file, its log and its episodes' work
directories go under the run directory (default results/bench/<time>/),
with bench.json (what was run, and the prices it is costed at) and
leaderboard.md / leaderboard.json, pareto_cost.svg and pareto_time.svg.

The leaderboard follows tools/core_score.py. A case with no submission
scores 0. A case that ended on an API or infrastructure error, or that was
not scored, is pending: it counts as neither 0 nor a score, and the model's
mean is marked incomplete until a --resume run finishes it. With --reps N a
case's reps are averaged first. size ok counts the parts built at the
specified size (volume within 5 %, every bounding-box extent within 2 %).
The score does not count size: part_v1 compares shapes normalised to their
own bounding boxes. The tier columns are each group's mean, by the same
rule. brief gap is, over the parts the model was scored on both ways, the
mean of (full score - brief score): how much of its score depends on being
given every dimension.

Beside the score, never combined with it (docs/METRICS.md, "Cost, tokens
and time"): its 95 % bootstrap interval over the cases; cost per case and
per solved case (cost-of-pass) at list price in USD; the model's time per
case (its calls that answered, median); output tokens per case; and a table
of the run's spend and where the tokens and seconds went. A price is
models.toml's (or another model's, price_as), else tools/prices.json's, the
one in effect on the day each episode started, frozen into bench.json when
the run starts; --reprice reads the current table instead.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.common.caseformat import DETAIL, DIFFICULTY  # noqa: E402
from tools.core_score import (cost_of, in_effect, prices, record_day, resolve, task_of,   # noqa: E402
                              to_usd, tokens_kept)

DEFAULT_CASES = "examples/task7"
SIZE_VOLUME_TOL = 0.05
SIZE_EXTENT_TOL = 0.02
NEAR = 0.90                       # the "≥0.90" column: cases a model got all but exactly right
SYMBOL = {"USD": "$", "INR": "₹", "EUR": "€", "CNY": "¥"}
BRIEF = " brief"                  # a brief's group: its tier and this
GROUPS = tuple(g for t in DIFFICULTY for g in (t, t + BRIEF))
# How the cost, token and time columns are computed (docs/METRICS.md, "Cost,
# tokens and time"); in leaderboard.json, so two runs say whether they compare.
METRICS_VERSION = "bench-efficiency-1 (2026-12-12)"
BOOTSTRAP = 2000                  # resamples of the cases for each 95 % interval
ZERO_PRICE = {"input": 0.0, "cached": 0.0, "output": 0.0, "currency": "USD"}


def _harness():
    import harness.run as R
    return R


# ── what to run ─────────────────────────────────────────────────────────────

def key_status(spec: str, R) -> str | None:
    """None when `spec` can be called here, else why not (never a key value)."""
    prefix, prov, _ = R.split_model(spec)
    if prov.kind == "mock":
        return None
    if prov.kind == "gemini":
        try:
            R.gemini_auth()
        except SystemExit:
            return "set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env"
        return None
    if prov.keys and not any(os.environ.get(k) for k in prov.keys):
        return f"set {' or '.join(prov.keys)} in .env"
    return None


def reads_images(entry: dict, R) -> bool:
    _, prov, _ = R.split_model(entry["model"])
    if entry.get("images") is False:
        return False
    return not (prov.opts is not None and prov.opts.get("images") is False)


def find_cases(specs: list[str], R) -> list[Path]:
    out: list[Path] = []
    for s in specs:
        out += [c for c in R.discover(s) if c not in out]
    return sorted(out)


def _manifest(case: Path) -> dict:
    try:
        return json.loads((Path(case) / "case.json").read_text())
    except (OSError, ValueError):
        return {}


def tier_of(case: Path) -> str | None:
    """The case's difficulty from its case.json, or None (a task without tiers)."""
    return _manifest(case).get("difficulty")


def detail_of(case: Path) -> str:
    """full or brief (case.json's detail; full when it says none)."""
    return _manifest(case).get("detail") or "full"


def group_of(case: Path) -> str | None:
    """The case's leaderboard group: its tier, or its tier + " brief"."""
    m = _manifest(case)
    t = m.get("difficulty")
    return None if t is None else t + BRIEF if m.get("detail") == "brief" else t


def pair_of(case: Path) -> str | None:
    """A brief's full case, labelled as the leaderboard labels cases (T7/case16)."""
    pair = _manifest(case).get("pair")
    return case_label(Path(case).parent / pair) if pair else None


def select(cases: list[Path], tiers: list[str] | None = None, per_tier: int | None = None,
           limit: int | None = None, detail: str | None = None) -> list[Path]:
    """--difficulty and --detail, then --per-tier, then --limit (round robin
    over the groups, easiest first); the result in case order."""
    if tiers:
        cases = [c for c in cases if tier_of(c) in tiers]
    if detail:
        cases = [c for c in cases if detail_of(c) == detail]
    groups: dict = {}
    for c in cases:
        groups.setdefault(group_of(c), []).append(c)
    if per_tier is not None:
        groups = {t: cs[:per_tier] for t, cs in groups.items()}
    order = [t for t in GROUPS if t in groups] + [t for t in groups if t not in GROUPS]
    picked: list[Path] = []
    if limit is None:
        picked = [c for t in order for c in groups[t]]
    else:
        queues = [list(groups[t]) for t in order]
        while len(picked) < limit and any(queues):
            for q in queues:
                if q and len(picked) < limit:
                    picked.append(q.pop(0))
    return sorted(picked)


def case_label(rec_or_path) -> str:
    """T7/case06: the task and the case directory, for a record or a path."""
    if isinstance(rec_or_path, dict):
        path = rec_or_path.get("case", "")
        return f"{task_of(path)}/{rec_or_path.get('case_id') or Path(path).name}"
    return f"{task_of(str(rec_or_path))}/{Path(rec_or_path).name}"


def plan(reg: dict, names: list[str] | None, cases: list[Path], effort: str | None, R) -> list[dict]:
    """One row per model: the entry, its effort, its cases, and `skip` (why
    it will not run) or None. A model whose spec names an [agents.<name>]
    runs through harness/agent_bridge.py (row["agent"])."""
    from envs.common.episode import shows_images
    from harness import agent_bridge, registry
    by_name = {m["name"]: m for m in reg["models"]}
    if names:
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SystemExit(f"--models: {', '.join(unknown)} not in {reg['file'] or 'models.toml'}; "
                             f"its models are {', '.join(by_name) or '(none)'}")
        chosen = [by_name[n] for n in names]
    else:
        chosen = [m for m in reg["models"] if m["enabled"]]
    rows = []
    for m in chosen:
        row = {"entry": m, "name": m["name"], "model": m["model"], "cases": cases, "skip": None, "note": None,
               "agent": None}
        ag = registry.agent_of(reg, m["model"])
        if ag:
            name, agent, model_id = ag
            row["agent"], row["agent_label"] = name, agent.get("label") or name
            # Its calls are priced at the list price of the model it called
            # (price_for), unless the entry gives a price of its own.
            if agent.get("bills") and not m.get("price") and not m.get("price_as"):
                row["entry"] = m = {**m, "price_model": f"{agent['bills']}/{model_id}"}
            row["effort"] = effort or m.get("effort")
            if agent.get("efforts") and row["effort"] and row["effort"] not in agent["efforts"]:
                row["skip"] = f"effort {row['effort']}: {name} takes {', '.join(agent['efforts'])}"
            else:
                row["skip"] = agent_bridge.check_agent(name, agent)
            reads = m.get("images", agent["images"])
        else:
            try:
                prefix, _, _ = R.split_model(m["model"])
                row["effort"] = effort or m.get("effort") or R.top_effort(prefix)
                R.check_effort(prefix, row["effort"])
                row["skip"] = key_status(m["model"], R)
            except SystemExit as e:
                row["effort"], row["skip"] = None, str(e).splitlines()[0]
            reads = None if row["skip"] else reads_images(m, R)
        if not row["skip"] and not reads:
            text = [c for c in cases if not shows_images(c)]
            if not text:
                row["skip"] = "reads no images, and every case shows images (try examples/task7)"
            elif len(text) < len(cases):
                k = len(cases) - len(text)
                row["note"] = (f"{k} case{'s' if k > 1 else ''} that show{'' if k > 1 else 's'} "
                               f"images left out: it reads none")
            row["cases"] = text
        rows.append(row)
    return rows


def command(row: dict, out: Path, a, rep: int, cases_arg: list[str]) -> list[str]:
    m = row["entry"]
    stem = f"{row['name']}_r{rep}" if a.reps > 1 else row["name"]
    if row.get("agent"):
        # An outside agent: its own loop, through harness/agent_bridge.py. Its
        # args go to the agent itself, after --.
        cmd = [sys.executable, str(ROOT / "harness/agent_bridge.py"), "--model", m["model"],
               "--cases", *cases_arg, "--out", str(out / f"{stem}.json"),
               "--work", str(out / "work" / stem), "--workers", str(a.workers), "--rep", str(rep)]
        if row["effort"]:
            cmd += ["--effort", row["effort"]]
        rounds = a.rounds or m.get("rounds")
        if rounds:
            cmd += ["--rounds", str(rounds)]
        if a.models_file:
            cmd += ["--models-file", str(a.models_file)]
        if a.resume:
            cmd += ["--resume"]
        return cmd + (["--", *m["args"]] if m.get("args") else [])
    cmd = [sys.executable, str(ROOT / "harness/run.py"), "--model", m["model"],
           "--cases", *cases_arg, "--out", str(out / f"{stem}.json"),
           "--work", str(out / "work" / stem), "--workers", str(a.workers), "--rep", str(rep)]
    if row["effort"]:
        cmd += ["--effort", row["effort"]]
    rounds = a.rounds or m.get("rounds")
    if rounds:
        cmd += ["--rounds", str(rounds)]
    for flag, key in (("--max-tokens", "max_tokens"), ("--context-tokens", "context_tokens")):
        if m.get(key):
            cmd += [flag, str(m[key])]
    if a.models_file:
        cmd += ["--models-file", str(a.models_file)]
    if a.resume:
        cmd += ["--resume"]
    return cmd + list(m.get("args", []))


def _listed(model: str, table: dict):
    """The model's prices in tools/prices.json as listed (one, or a dated
    list), by exact id or a dated snapshot of it, or None."""
    if model in table and not model.startswith("_"):
        return table[model]
    m = re.fullmatch(r"(.+)-\d{8}", model)
    return table.get(m.group(1)) if m else None


def price_for(entry: dict, table: dict) -> tuple[object, str | None]:
    """(the prices a model's cost is computed from, where they come from):
    a mock model makes no API call and costs 0; else its models.toml price;
    else, with price_as, that model's tools/prices.json price, imputed; else
    its own tools/prices.json price; else (None, None), price unknown."""
    if entry["model"].startswith("mock/"):
        return ZERO_PRICE, "mock: no API call"
    if entry.get("price"):
        return entry["price"], "models.toml"
    if entry.get("price_as"):
        p = _listed(entry["price_as"], table)
        return (p, f"imputed: {entry['price_as']}'s list price") if p else (None, None)
    if entry.get("price_model"):
        # An outside agent's calls, at the list price of the model it called
        # ([agents.<name>] bills): what the calls cost, not an imputation.
        p = _listed(entry["price_model"], table)
        return (p, f"tools/prices.json ({entry['price_model']})") if p else (None, None)
    p = _listed(entry["model"], table)
    return (p, "tools/prices.json") if p else (None, None)


def run_one(cmd: list[str], log: Path, live: bool, label: str) -> int:
    """Run one harness process, its output to `log` (and the terminal when
    `live`); its exit status."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line)
            if live:
                print(f"[{label}] {line}", end="", flush=True)
        return p.wait()


# ── leaderboard ─────────────────────────────────────────────────────────────

def size_ok(score: dict | None) -> bool | None:
    """The part was built at the specified size, or None when the record
    carries no size columns (a task without size_diagnostics)."""
    if not isinstance(score, dict) or not isinstance(score.get("volume_ratio"), (int, float)):
        return None
    ext = score.get("extent_ratios") or []
    return (abs(score["volume_ratio"] - 1) <= SIZE_VOLUME_TOL
            and all(abs(e - 1) <= SIZE_EXTENT_TOL for e in ext))


def tier_means(cases: dict, tiers: dict) -> dict:
    """{tier: {"score", "resolved", "pending"}} over a model's per-case states."""
    out: dict = {}
    for label, v in cases.items():
        t = out.setdefault(tiers.get(label) or "-", {"values": [], "pending": 0})
        if v["state"] == "pending":
            t["pending"] += 1
        else:
            t["values"].append(v["score"])
    return {t: {"score": statistics.fmean(d["values"]) if d["values"] else None,
                "resolved": len(d["values"]), "pending": d["pending"]} for t, d in out.items()}


def brief_gap(cases: dict, pairs: dict) -> dict | None:
    """{"gap", "n"}: the mean of (full - brief) over the pairs (brief label ->
    full label) with both cases resolved, or None when there is no such pair."""
    d = [cases[full]["score"] - cases[brief]["score"] for brief, full in pairs.items()
         if cases.get(brief, {}).get("state") in ("scored", "no_answer")
         and cases.get(full, {}).get("state") in ("scored", "no_answer")]
    return {"gap": statistics.fmean(d), "n": len(d)} if d else None


def episode_figures(rec: dict, price, day: str | None, fx: dict | None) -> dict:
    """What one record (one episode) cost, used and took. cost: USD at the
    price in effect on `day` (None: no price); cost_native: in the price's
    currency. Tokens follow tools/core_score.tokens_kept (no discarded
    replies). Times are the record's `time` (harness/run.py time_record);
    None on a record from before it was kept."""
    tok = rec.get("tokens") or {}
    p = in_effect(price, day)
    c = cost_of(p, tok)
    cur = (p or {}).get("currency", "USD")
    kept = tokens_kept(tok)
    t = rec.get("time") or {}
    w = rec.get("waits") or {}
    pc = tok.get("per_call") or []
    told = [x for x in pc if "reasoning" in x]
    prior = rec.get("prior_attempts") or []
    prior_cost, prior_native = [], []
    for pa in prior:
        pp = in_effect(price, record_day(pa) or day)
        native = cost_of(pp, pa.get("tokens") or {})["cost"]
        prior_native.append(native)
        prior_cost.append(to_usd(native, (pp or {}).get("currency", "USD"), fx))
    return {
        "cost": to_usd(c["cost"], cur, fx), "cost_native": c["cost"], "currency": cur,
        "estimated": c["estimated"], "lower_bound": c["lower_bound"],
        "input": kept["input"], "output": kept["output"],
        "input_all": tok.get("input", 0) or 0, "cached": tok.get("cached", 0) or 0,
        "reasoning": sum(x["reasoning"] for x in told) if told else None,
        "reasoning_of": sum(x.get("output", 0) or 0 for x in told) if told else None,
        "calls": tok.get("calls", 0) or 0, "calls_failed": tok.get("calls_failed", 0) or 0,
        "usage_unknown": tok.get("calls_usage_unknown", 0) or 0,
        "truncated": tok.get("truncated_replies", 0) or 0,
        "retries": sum(w.get(k, 0) or 0 for k in ("rate_limit_waits", "stalls", "transient_retries",
                                                   "no_fence_retries")),
        "model_s": t.get("model"), "wait_s": (t.get("waits", 0) + t.get("failed_calls", 0)) if t else None,
        "sandbox_s": t.get("sandbox"), "wall_s": rec.get("seconds"),
        "prior_cost": (sum(prior_cost) if all(x is not None for x in prior_cost) else None) if prior else 0.0,
        "prior_native": (sum(prior_native) if all(x is not None for x in prior_native) else None) if prior else 0.0,
        "prior_n": len(prior),
    }


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _pct(xs: list, q: float) -> float | None:
    """The q-th percentile (0..1) of xs, nearest rank."""
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))] if xs else None


def interval(cases: list, stat, n: int = BOOTSTRAP, seed: int = 0) -> list | None:
    """A 95 % bootstrap interval of stat(cases) over resampled cases (the
    case is the unit: its reps are averaged first). None below 2 cases. An
    end that is unbounded (a resample with nothing solved) is None."""
    if len(cases) < 2:
        return None
    rng = random.Random(seed)
    got = []
    for _ in range(n):
        v = stat([cases[rng.randrange(len(cases))] for _ in cases])
        if v is not None:
            got.append(v)
    if not got:
        return None
    got.sort()
    lo, hi = got[int(0.025 * len(got))], got[min(len(got) - 1, int(0.975 * len(got)))]
    return [None if math.isinf(lo) else lo, None if math.isinf(hi) else hi]


def _per_solved(cases: list) -> float | None:
    """Cost per solved episode over `cases`: their episodes' cost over their
    episodes at NEAR or above; inf when none is; None when a cost is unknown."""
    if any(c["cost_sum"] is None for c in cases):
        return None
    solved = sum(c["solved"] for c in cases)
    return sum(c["cost_sum"] for c in cases) / solved if solved else math.inf


def model_row(m: dict, files: list[Path], table: dict, tiers: dict | None = None,
              pairs: dict | None = None, fx: dict | None = None, reprice: bool = False) -> dict:
    """The leaderboard row of one model from its results files (one per rep).

    Score: as tools/core_score.py. Cost, tokens and time: each episode's
    (episode_figures), averaged over a case's reps first, then over the cases
    that resolved (scored or no answer); a pending case is in the run's
    spend only. cost/solved: the resolved episodes' cost over those that
    scored NEAR or above (cost-of-pass); inf when none did."""
    recs, effort = [], None
    agent_versions: dict[str, int] = {}
    agent_limits = None
    for i, f in enumerate(files):
        if f.exists():
            data = json.loads(f.read_text())
            effort = effort or data.get("effort")
            for r in data.get("cases", []):
                recs.append((r, data.get("started")))
                info = r.get("agent_info") or {}
                if info.get("version"):
                    v = info["version"] + ("+dirty" if info.get("dirty") else "")
                    agent_versions[v] = agent_versions.get(v, 0) + 1
                agent_limits = agent_limits or r.get("agent_limits")
    # The price frozen in bench.json at run time (price_for), unless
    # --reprice; a bench.json from before that froze only models.toml prices.
    price, source = (m.get("price"), m.get("price_from") or ("models.toml" if m.get("price") else None))
    if price is None or (reprice and source != "models.toml"):
        # --reprice re-reads tools/prices.json; a models.toml price stays the
        # one the run was given (this report does not read models.toml).
        price, source = price_for({k: v for k, v in m.items() if k != "price"}, table)
    per_case: dict[str, list] = {}
    for r, started in recs:
        per_case.setdefault(case_label(r), []).append(
            (r, episode_figures(r, price, record_day(r, started), fx)))
    cases, values, resolved_figs = {}, [], []
    no_answer = pending = near = 0
    sizes = []
    for label in sorted(per_case):
        rs = per_case[label]
        states = [resolve(r) for r, _ in rs]
        sizes += [s for s in (size_ok(r.get("score")) for r, _ in rs) if s is not None]
        if any(st == "pending" for st, _, _ in states):
            pending += 1
            cases[label] = {"state": "pending", "why": next(w for st, _, w in states if st == "pending")}
            continue
        v = statistics.fmean(val for _, val, _ in states)
        values.append(v)
        none = all(st == "no_submission" for st, _, _ in states)
        no_answer += none
        near += v >= NEAR
        figs = [f for _, f in rs]
        costs = [f["cost"] for f in figs]
        cf = {"score": v, "solved": sum(1 for _, val, _ in states if val >= NEAR), "episodes": len(figs),
              "cost": None if None in costs else statistics.fmean(costs),
              "cost_sum": None if None in costs else sum(costs)}
        for k in ("input", "output", "calls", "retries", "model_s", "sandbox_s", "wall_s", "wait_s"):
            cf[k] = _mean(f[k] for f in figs)
        resolved_figs += figs
        cases[label] = {"state": "no_answer" if none else "scored", "score": v,
                        "why": states[0][2] if none else "", "cost": cf["cost"],
                        "model_s": cf["model_s"], "output": cf["output"], "_f": cf}
    expected = m.get("n_cases")
    missing = max(0, (expected or 0) - len(per_case))
    done = [c["_f"] for c in cases.values() if "_f" in c]
    priced = price is not None and all(c["cost"] is not None for c in done)
    allfigs = [f for rs in per_case.values() for _, f in rs]
    spend = [f["cost"] for f in allfigs] + [f["prior_cost"] for f in allfigs]
    native = [f["cost_native"] for f in allfigs] + [f["prior_native"] for f in allfigs]
    out_r = [f for f in resolved_figs if f["reasoning"] is not None]
    model_s = [c["model_s"] for c in done]
    cache_in = sum(f["input_all"] for f in resolved_figs)
    for c in cases.values():
        c.pop("_f", None)
    first = in_effect(price) or {}
    return {
        "name": m["name"], "model": m["model"], "effort": effort,
        # an outside agent (harness/agent_bridge.py): its own loop, tools and prompts
        "agent": m.get("agent"), "agent_label": m.get("agent_label"),
        "agent_versions": agent_versions or None, "agent_limits": agent_limits,
        "shown": m["name"] + (" ‡" if m.get("agent") else ""),
        "score": statistics.fmean(values) if values else None,
        "score_ci": interval(done, lambda cs: statistics.fmean(c["score"] for c in cs)),
        "complete": bool(values) and pending == 0 and missing == 0,
        "resolved": len(values), "cases": len(per_case), "expected": expected,
        "pending": pending, "missing": missing, "no_answer": no_answer, "near": near,
        "size_ok": sum(sizes), "size_n": len(sizes),
        # cost: USD (the price's currency converted at tools/prices.json _fx)
        "price_from": source, "currency": first.get("currency", "USD"),
        "imputed": bool(source and source.startswith("imputed")),
        "cost_per_case": _mean(c["cost"] for c in done) if priced and done else None,
        "cost_per_case_ci": interval(done, lambda cs: statistics.fmean(c["cost"] for c in cs)) if priced else None,
        "cost_per_solved": (None if not priced or not done
                            else None if math.isinf(_per_solved(done)) else _per_solved(done)),
        "cost_per_solved_ci": interval(done, _per_solved) if priced else None,
        "cost_per_point": (sum(c["cost_sum"] for c in done) / sum(c["score"] * c["episodes"] for c in done)
                           if priced and done and sum(c["score"] for c in done) else None),
        "solved_episodes": sum(c["solved"] for c in done), "episodes": sum(c["episodes"] for c in done),
        "spend": sum(spend) if price is not None and None not in spend else None,
        "spend_native": (sum(native) if price is not None and None not in native else None),
        "prior_attempts": sum(f["prior_n"] for f in allfigs),
        "estimated": any(f["estimated"] for f in allfigs),
        "lower_bound": any(f["lower_bound"] for f in allfigs),
        # tokens, each provider's own count (not comparable across tokenizers)
        "input_per_case": _mean(c["input"] for c in done),
        "output_per_case": _mean(c["output"] for c in done),
        "cache_hit": sum(f["cached"] for f in resolved_figs) / cache_in if cache_in else None,
        "reasoning_share": (sum(f["reasoning"] for f in out_r) / sum(f["reasoning_of"] for f in out_r)
                            if out_r and sum(f["reasoning_of"] for f in out_r) else None),
        "calls_per_case": _mean(c["calls"] for c in done),
        "calls_failed": sum(f["calls_failed"] for f in resolved_figs),
        "usage_unknown": sum(f["usage_unknown"] for f in resolved_figs),
        "truncated": sum(f["truncated"] for f in resolved_figs),
        "retries_per_case": _mean(c["retries"] for c in done),
        # seconds: model = its calls that answered; indicative, never a rank
        "model_s_median": statistics.median([s for s in model_s if s is not None]) if any(
            s is not None for s in model_s) else None,
        "model_s_p90": _pct(model_s, 0.9),
        "wait_s_per_case": _mean(c["wait_s"] for c in done),
        "sandbox_s_per_case": _mean(c["sandbox_s"] for c in done),
        "wall_s_median": statistics.median([c["wall_s"] for c in done if c["wall_s"] is not None])
        if any(c["wall_s"] is not None for c in done) else None,
        "per_case": cases, "tiers": tier_means(cases, tiers or {}),
        "brief_gap": brief_gap(cases, pairs or {}),
        "failed": m.get("failed"), "skip": m.get("skip"), "note": m.get("note"),
    }


def _money(v: float | None, cur: str) -> str:
    if v is None:
        return "-"
    if v == 0:
        return f"{SYMBOL.get(cur, cur + ' ')}0"
    nd = 2 if v >= 1 else 3 if v >= 0.01 else 4
    return f"{SYMBOL.get(cur, cur + ' ')}{v:,.{nd}f}"


def _flags(r: dict) -> str:
    """~ estimated, ? a lower bound, † imputed (see the legend)."""
    return ((" ~" if r["estimated"] else "") + (" ?" if r["lower_bound"] else "")
            + (" †" if r["imputed"] else ""))


def _num(v, nd: int = 0, unit: str = "") -> str:
    return "-" if v is None else f"{v:,.{nd}f}{unit}"


def _ci(ci: list | None, nd: int = 3, money: bool = False) -> str:
    if not ci:
        return "-"
    f = (lambda v: "∞" if v is None else _money(v, "USD")) if money else (lambda v: "-" if v is None else f"{v:.{nd}f}")
    return f"{f(ci[0])}–{f(ci[1])}"


def _solved_cell(r: dict) -> str:
    if r["cost_per_case"] is None:
        return "-"
    if r["solved_episodes"] == 0:
        return "∞ (none solved)" if r["cost_per_case"] else "- (none solved)"
    return _money(r["cost_per_solved"], "USD") + _flags(r)


def leaderboard(out: Path, reprice: bool = False) -> tuple[str, dict]:
    """leaderboard.md text and leaderboard.json data for the run in `out`
    (and the score-against-cost and score-against-time charts beside them,
    pareto_cost.svg and pareto_time.svg, when written by write_leaderboard).
    Prices: those frozen in bench.json when the run started; with `reprice`,
    the current tools/prices.json (its prices and its exchange rates)."""
    man = json.loads((out / "bench.json").read_text())
    table = prices()
    fx = table.get("_fx") if reprice or "fx" not in man else man["fx"]
    case_tiers = man.get("case_tiers") or {}
    case_pairs = {b: f for b, f in (man.get("case_pairs") or {}).items() if f in case_tiers}
    rows, skipped = [], []
    for m in man["models"]:
        if m.get("skip"):
            skipped.append(m)
            continue
        rows.append(model_row(m, [out / f for f in m["files"]], table, case_tiers, case_pairs, fx, reprice))
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), r["name"]))
    present = [t for t in GROUPS if t in case_tiers.values()]
    counts = {t: sum(1 for v in case_tiers.values() if v == t) for t in present}
    tier_head = "".join(f" {t} ({counts[t]}) |" for t in present)
    gap_head = f" brief gap ({len(case_pairs)}) |" if case_pairs else ""
    lines = [f"# BenchCAD bench: {man['started']}", "",
             f"Cases: {' '.join(man['cases_arg'])} ({man['n_cases']}"
             + (", " + ", ".join(f"{counts[t]} {t}" for t in present) if present else "") + ")"
             + (f"  selection: {man['selection']}" if man.get("selection") else "")
             + f"  rounds: {man.get('rounds') or 'default (60)'}  reps: {man['reps']}", "",
             "| # | model | effort | score | 95% CI |" + tier_head + gap_head
             + " ≥0.90 | no answer | pending | size ok | cost/case | cost/solved | model time/case | out tok/case |",
             "|---|---|---|---|---|" + "---|" * (len(present) + bool(case_pairs))
             + "---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        score = "-" if r["score"] is None else f"{r['score']:.3f}" + ("" if r["complete"] else " *")
        size = f"{r['size_ok']}/{r['size_n']}" if r["size_n"] else "-"
        cost = "-" if r["cost_per_case"] is None else _money(r["cost_per_case"], "USD") + _flags(r)
        cells = ""
        for t in present:
            tm = r["tiers"].get(t)
            cells += (" - |" if not tm or tm["score"] is None else
                      f" {tm['score']:.3f}{' *' if tm['pending'] else ''} |")
        if case_pairs:
            g = r["brief_gap"]
            if g is None:
                cells += " - |"
            else:
                partial = "" if g["n"] == len(case_pairs) else f" ({g['n']})"
                cells += f" {g['gap']:+.3f}{partial} |"
        share = f" ({r['reasoning_share']:.0%} reasoning)" if r["reasoning_share"] is not None else ""
        lines.append(f"| {i} | {r['shown']} | {r['effort'] or '-'} | {score} | {_ci(r['score_ci'])} |{cells} "
                     f"{r['near']}/{r['resolved']} | {r['no_answer']} | {r['pending'] + r['missing']} | {size} | "
                     f"{cost} | {_solved_cell(r)} | {_num(r['model_s_median'], 0, ' s')} | "
                     f"{_num(r['output_per_case'])}{share} |")
    notes = []
    if any(not r["complete"] for r in rows):
        notes.append("\\* incomplete: the mean is over the resolved cases only. Pending cases (API or "
                     "infrastructure errors, not yet scored, or never run) count as neither 0 nor a score; "
                     "finish them with `--out <this dir> --resume`.")
    for r in rows:
        if r["agent"]:
            ver = ", ".join(f"{v} ({n} episodes)" if len(r["agent_versions"]) > 1 else v
                            for v, n in r["agent_versions"].items()) if r["agent_versions"] else "version not reported"
            lim = r["agent_limits"] or {}
            given = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in lim.items() if v is not None)
            notes.append(f"{r['shown']}: {r['agent_label'] or r['agent']}'s own agent and harness ({ver}), run "
                         f"through harness/agent_bridge.py: the same cases, inputs and scorer as the rows without "
                         f"‡, but its own loop, tools, prompts and limits ({given or 'not reported'}), not this "
                         f"repo's 60 rounds and 500k-token budget. Its tokens and seconds are as it reported them; "
                         f"sandbox s/case is its tool time. A comparison of systems, not of models.")
        if r["failed"]:
            notes.append(f"{r['name']}: {'harness/agent_bridge.py' if r['agent'] else 'harness/run.py'} "
                         f"{r['failed']} (see {r['name']}.log)")
        if r["note"]:
            notes.append(f"{r['name']}: {r['note']}")
        if r["price_from"] is None and r["resolved"]:
            notes.append(f"{r['name']}: no price for {r['model']} (models.toml price or price_as, or "
                         f"tools/prices.json), or none in effect on the run's days: cost unknown")
    for m in skipped:
        notes.append(f"{m['name']} ({m['model']}) not run: {m['skip']}")
    if notes:
        lines += [""] + [f"- {n}" for n in notes]
    # ── where the money and the time went ───────────────────────────────────
    if rows:
        lines += ["", "## Cost, tokens and time", "",
                  "| model | priced from | run spend | in tok/case | cache hit | out tok/case | calls/case | "
                  "failed calls | usage unknown | truncated | retries/case | model s p50 / p90 | "
                  "harness waits s/case | sandbox s/case | wall s p50 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            native = (f" ({_money(r['spend_native'], r['currency'])})"
                      if r["currency"] != "USD" and r["spend_native"] is not None else "")
            spend = _money(r["spend"], "USD") + native + _flags(r) if r["spend"] is not None else "-"
            lines.append(
                f"| {r['shown']} | {r['price_from'] or 'unknown'} | {spend} | {_num(r['input_per_case'])} | "
                f"{_num(None if r['cache_hit'] is None else 100 * r['cache_hit'], 0, ' %')} | "
                f"{_num(r['output_per_case'])} | {_num(r['calls_per_case'], 1)} | {r['calls_failed']} | "
                f"{r['usage_unknown']} | {r['truncated']} | {_num(r['retries_per_case'], 1)} | "
                f"{_num(r['model_s_median'])} / {_num(r['model_s_p90'])} | {_num(r['wait_s_per_case'])} | "
                f"{_num(r['sandbox_s_per_case'])} | {_num(r['wall_s_median'])} |")
        total = [r["spend"] for r in rows]
        when = man.get("prices_version") if not reprice else table.get("_version")
        rate = "; ".join(f"{SYMBOL.get(c, c + ' ')}{v['per_usd']:g} per $ ({v.get('date', '?')})"
                         for c, v in (fx or {}).items() if isinstance(v, dict) and v.get("per_usd"))
        lines += ["", f"Run spend, all models: "
                  + (_money(sum(total), "USD") if None not in total else
                     _money(sum(t for t in total if t is not None), "USD") + ", not counting the models with no price")
                  + ", every record counted (pending and errored ones, and the attempts --resume replaced). "
                  + f"Prices: tools/prices.json {when or '(version not recorded)'}"
                  + (" as of now (--reprice)" if reprice else ", frozen in bench.json when the run started"
                     if man.get("prices_version") else "")
                  + (f"; converted to USD at {rate}" if rate and any(r["currency"] != "USD" for r in rows) else "")
                  + ". Metrics: " + man.get("metrics_version", METRICS_VERSION) + "."
                  + (f" Ran with --workers {man['workers']} --jobs {man['jobs']}." if man.get("workers") else "")]
    shown = [r for r in rows if r["score"] is not None]
    if any(r["cost_per_case"] for r in shown):
        lines += ["", "![score against cost per case](pareto_cost.svg)"]
    if any(r["model_s_median"] for r in shown):
        lines += ["", "![score against model time per case](pareto_time.svg)"]
    labels = sorted({c for r in rows for c in r["per_case"]})
    if rows and labels:
        lines += ["", "## Per case", "", "| case | tier | " + " | ".join(r["shown"] for r in rows) + " |",
                  "|---|---|" + "---|" * len(rows)]
        for c in labels:
            cells = []
            for r in rows:
                v = r["per_case"].get(c)
                cells.append("" if v is None else "pending" if v["state"] == "pending"
                             else "0 (no answer)" if v["state"] == "no_answer" else f"{v['score']:.3f}")
            lines.append(f"| {c} | {case_tiers.get(c) or '-'} | " + " | ".join(cells) + " |")
    lines += ["", "score: part_v1, the mean over cases (0..1); 95% CI: a bootstrap over the cases (with few "
              "cases it is wide: two models whose intervals overlap are not told apart); a tier column is "
              "that tier's mean"
              + (", and a brief column the mean over the same parts described as briefs. brief gap: "
                 "the mean of (full - brief) over the parts scored both ways, (n) when not all were; "
                 "above 0, the model loses score when it must work out what the brief leaves to "
                 "standards and relations" if case_pairs else "") + ". "
              "≥0.90: cases at 0.90 or above. "
              "size ok: built at the specified size (volume within 5 %, extents within 2 %); "
              "not part of the score. "
              "cost/case: list price in USD, the mean over the resolved cases of a case's episodes. "
              "cost/solved: the resolved episodes' cost over those at 0.90 or above (cost-of-pass); "
              "∞ when none was. ~ estimated (per-call sizes not recorded), ? a lower bound (calls that "
              "failed or sent no usage may have billed more), † imputed (billed by a plan; priced at "
              "another model's list price). "
              "model time/case: the median over cases of the seconds the model's calls took to answer "
              "(no retries, waits or sandbox); measured from this machine on these days, so indicative, "
              "never a rank. out tok/case: output tokens per case in the provider's own count (thinking "
              "included; not comparable across tokenizers), with the share the provider reports as "
              "reasoning. Cost and score are never combined into one number."]
    return "\n".join(lines) + "\n", {"started": man["started"], "cases": man["cases_arg"],
                                    "n_cases": man["n_cases"], "case_tiers": case_tiers,
                                    "case_pairs": case_pairs,
                                    "metrics_version": man.get("metrics_version", METRICS_VERSION),
                                    "prices_version": man.get("prices_version") if not reprice else table.get("_version"),
                                    "repriced": reprice, "fx": fx, "rows": rows,
                                    "skipped": [{"name": m["name"], "model": m["model"], "why": m["skip"]}
                                                for m in skipped]}


# ── charts ──────────────────────────────────────────────────────────────────

CHART_CSS = """
.surface { fill: #ffffff; } .grid { stroke: #e6e6e6; stroke-width: 1; }
.axis { stroke: #bdbdbd; stroke-width: 1; } .ink { fill: #191919; } .ink2 { fill: #666666; }
.front { stroke: #257de0; stroke-width: 2; fill: none; }
.on { fill: #257de0; stroke: #ffffff; stroke-width: 2; } .off { fill: #ffffff; stroke: #257de0; stroke-width: 2; }
text { font: 12px system-ui, -apple-system, 'Segoe UI', sans-serif; }
@media (prefers-color-scheme: dark) {
 .surface { fill: #191919; } .grid { stroke: #333333; } .axis { stroke: #555555; }
 .ink { fill: #efefef; } .ink2 { fill: #9c9c9c; } .front { stroke: #338ced; }
 .on { fill: #338ced; stroke: #191919; } .off { fill: #191919; stroke: #338ced; }
}"""


def frontier(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """The points no other point beats on both axes (lower x, higher score):
    the Pareto frontier, in x order."""
    best, out = -math.inf, []
    for x, y, name in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            out.append((x, y, name))
            best = y
    return out


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _label_spot(px: float, py: float, name: str, marks: list, placed: list, box: tuple, line: list):
    """Where a point's label goes: the first spot around the point (right,
    below right, above right, left, above, below) whose box stays in the plot
    and clears every other label, every point and the frontier's line (`line`:
    points along it); right when none does. 12 px text, about 6.6 px a
    character. Appends the box taken to `placed`."""
    w, h = 6.6 * len(name) + 2, 14.0
    spots = [(px + 9, py + 4, "start", px + 9, py - 9), (px + 7, py + 19, "start", px + 7, py + 6),
             (px + 7, py - 9, "start", px + 7, py - 22), (px - 9, py + 4, "end", px - 9 - w, py - 9),
             (px, py - 10, "middle", px - w / 2, py - 22), (px, py + 20, "middle", px - w / 2, py + 8)]

    def clear(x0, y0):
        x1, y1 = x0 + w, y0 + h
        if x0 < box[0] or x1 > box[2] or y0 < box[1] - 18 or y1 > box[3]:
            return False
        if any(x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1 for b in placed):
            return False
        if any(x0 - 2 < lx < x1 + 2 and y0 - 2 < ly < y1 + 2 for lx, ly in line):
            return False
        return not any(x0 - 6 < mx < x1 + 6 and y0 - 6 < my < y1 + 6 for mx, my in marks
                       if (mx, my) != (px, py))
    for lx, ly, anchor, x0, y0 in spots:
        if clear(x0, y0):
            placed.append((x0, y0, x0 + w, y0 + h))
            return lx, ly, anchor
    lx, ly, anchor, x0, y0 = spots[0] if px + 9 + w <= box[2] else spots[1]
    placed.append((x0, y0, x0 + w, y0 + h))
    return lx, ly, anchor


def pareto_svg(rows: list[dict], key: str, label: str, fmt, better: str = "cheaper") -> str | None:
    """Score (y) against `key` (x, log scale) for the models with both, as a
    standalone SVG: a point per model, labelled, the frontier filled and
    joined. None when fewer than one model has both. Models at 0 (mock) are
    named in the caption, not plotted on a log axis."""
    # the effort beside the name: one model at two efforts is two points
    def shown(r: dict) -> str:
        return (r.get("shown") or r["name"]) + (f" ({r['effort']})" if r.get("effort") else "")
    pts = [(r[key], r["score"], shown(r)) for r in rows if r.get(key) and r["score"] is not None]
    zero = [shown(r) for r in rows if r.get(key) == 0 and r["score"] is not None]
    if not pts:
        return None
    W, H, L, R, T, B = 640, 420, 64, 24, 60, 56
    lo, hi = min(p[0] for p in pts), max(p[0] for p in pts)
    lo_e, hi_e = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    if hi_e == lo_e:
        hi_e += 1

    def X(v):
        return L + (math.log10(v) - lo_e) / (hi_e - lo_e) * (W - L - R)

    def Y(v):
        return T + (1 - v) * (H - T - B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'role="img" aria-label="score against {_esc(label)}">', f"<style>{CHART_CSS}</style>",
           f'<rect class="surface" x="0" y="0" width="{W}" height="{H}"/>',
           f'<text class="ink" x="{L}" y="22" font-weight="600">Score against {_esc(label)}</text>',
           f'<text class="ink2" x="{L}" y="40">Log scale. Filled: on the frontier, where no other model '
           f'is both {better} and better.</text>']
    for k in range(6):
        y = k / 5
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(y):.1f}" y2="{Y(y):.1f}"/>')
        out.append(f'<text class="ink2" x="{L - 8}" y="{Y(y) + 4:.1f}" text-anchor="end">{y:.1f}</text>')
    steps = (1, 2, 5) if hi_e - lo_e <= 2 else (1,)
    for e in range(lo_e, hi_e + 1):
        for s in steps:
            v = s * 10 ** e
            if 10 ** lo_e <= v <= 10 ** hi_e:
                out.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T}" y2="{H - B}"/>')
                out.append(f'<text class="ink2" x="{X(v):.1f}" y="{H - B + 18}" text-anchor="middle">'
                           f'{_esc(fmt(v))}</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>')
    out.append(f'<text class="ink2" x="{(L + W - R) / 2:.0f}" y="{H - 14}" text-anchor="middle">'
               f'{_esc(label)}' + (f" (not shown, at 0: {_esc(', '.join(zero))})" if zero else "") + "</text>")
    out.append(f'<text class="ink2" transform="translate(16 {(T + H - B) / 2:.0f}) rotate(-90)" '
               f'text-anchor="middle">score (part_v1)</text>')
    front = frontier(pts)
    if len(front) > 1:
        out.append('<polyline class="front" points="'
                   + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in front) + '"/>')
    on = {n for _, _, n in front}
    marks = [(X(x), Y(y)) for x, y, _ in pts]
    line = []
    for (xa, ya, _), (xb, yb, _) in zip(front, front[1:]):
        (ax, ay), (bx, by) = (X(xa), Y(ya)), (X(xb), Y(yb))
        n = max(1, int(math.hypot(bx - ax, by - ay) / 3))
        line += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n + 1)]
    placed: list[tuple[float, float, float, float]] = []
    for x, y, name in sorted(pts, key=lambda p: -p[1]):
        px, py = X(x), Y(y)
        lx, ly, anchor = _label_spot(px, py, name, marks, placed, (L, T, W - R, H - B), line)
        out.append(f'<g><title>{_esc(name)}: score {y:.3f}, {_esc(fmt(x))}</title>'
                   f'<circle class="{"on" if name in on else "off"}" cx="{px:.1f}" cy="{py:.1f}" r="5"/>'
                   f'<text class="ink" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">'
                   f'{_esc(name)}</text></g>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_leaderboard(out: Path, reprice: bool = False) -> str:
    text, data = leaderboard(out, reprice)
    (out / "leaderboard.md").write_text(text)
    (out / "leaderboard.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    for name, key, label, fmt, better in (
            ("pareto_cost.svg", "cost_per_case", "cost per case (USD, list price)",
             lambda v: _money(v, "USD"), "cheaper"),
            ("pareto_time.svg", "model_s_median", "model time per case (s, median)",
             lambda v: f"{v:g} s", "faster")):
        svg = pareto_svg(data["rows"], key, label, fmt, better)
        if svg:
            (out / name).write_text(svg)
        else:
            (out / name).unlink(missing_ok=True)
    return text


# ── main ────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark the models of models.toml on a set of cases.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None,
                    help="comma-separated names from models.toml (default: every enabled model). "
                         "A disabled model runs when it is named")
    ap.add_argument("--cases", nargs="+", default=[DEFAULT_CASES],
                    help=f"case dirs or trees (default: {DEFAULT_CASES})")
    ap.add_argument("--difficulty", default=None,
                    help=f"comma-separated tiers to keep: {', '.join(DIFFICULTY)} (default: all)")
    ap.add_argument("--detail", default=None, choices=DETAIL,
                    help="only the cases described in full, or only the briefs (default: both)")
    ap.add_argument("--per-tier", type=int, default=None, metavar="N",
                    help="at most N cases of each group (a tier, or a tier's briefs), the first in case order")
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="at most N cases in all, taken from the groups in turn, easiest first")
    ap.add_argument("--models-file", type=Path, default=None, help="default: models.toml, or $BENCHCAD_MODELS")
    ap.add_argument("--effort", default=None, help="this level for every model (default: each model's own)")
    ap.add_argument("--rounds", type=int, default=None,
                    help="rounds per episode for every model (default: 60, the reportable setting)")
    ap.add_argument("--reps", type=int, default=1, help="runs of each case per model (default 1)")
    ap.add_argument("--workers", type=int, default=2,
                    help="episodes at once within a model (default 2); each sandbox may take 2 GB")
    ap.add_argument("--jobs", type=int, default=1,
                    help="models at once (default 1). Above 1 the output goes to the logs only")
    ap.add_argument("--out", type=Path, default=None, help="the run directory (default results/bench/<time>)")
    ap.add_argument("--resume", action="store_true",
                    help="with --out: keep what finished, run what did not (harness/run.py --resume)")
    ap.add_argument("--check", action="store_true", help="say what would run, and run nothing")
    ap.add_argument("--report", type=Path, default=None, metavar="DIR",
                    help="print and rewrite the leaderboard of the run in DIR; run nothing")
    ap.add_argument("--reprice", action="store_true",
                    help="with --report: price the run at the current tools/prices.json (prices and exchange "
                         "rate), not at the prices frozen in its bench.json when it ran")
    a = ap.parse_args(argv)

    if a.reprice and not a.report:
        raise SystemExit("--reprice goes with --report <run directory>")
    if a.report:
        if not (a.report / "bench.json").exists():
            raise SystemExit(f"--report {a.report}: no bench.json there")
        print(write_leaderboard(a.report, a.reprice), end="")
        return 0
    if a.reps < 1 or a.workers < 1 or a.jobs < 1:
        raise SystemExit("--reps, --workers and --jobs are at least 1")
    if (a.per_tier is not None and a.per_tier < 1) or (a.limit is not None and a.limit < 1):
        raise SystemExit("--per-tier and --limit are at least 1")
    want = [t.strip() for t in a.difficulty.split(",") if t.strip()] if a.difficulty else None
    if want and set(want) - set(DIFFICULTY):
        raise SystemExit(f"--difficulty: {', '.join(sorted(set(want) - set(DIFFICULTY)))}: "
                         f"the tiers are {', '.join(DIFFICULTY)}")
    if a.resume and not a.out:
        raise SystemExit("--resume needs --out <the run directory to finish>")

    R = _harness()
    reg = R.load_registry(a.models_file)
    found = find_cases(a.cases, R)
    if not found:
        raise SystemExit(f"--cases {' '.join(a.cases)}: no cases found")
    cases = select(found, want, a.per_tier, a.limit, a.detail)
    selection = " ".join(f"{k} {v}" for k, v in (("--difficulty", a.difficulty), ("--detail", a.detail),
                                                  ("--per-tier", a.per_tier), ("--limit", a.limit)) if v)
    if not cases:
        raise SystemExit(f"--cases {' '.join(a.cases)} {selection}: no case is left")
    names = [n.strip() for n in a.models.split(",") if n.strip()] if a.models else None
    rows = plan(reg, names, cases, a.effort, R)
    if not rows:
        raise SystemExit(f"{reg['file'] or 'models.toml'}: no enabled models; add [[models]] or name some with --models")

    width = max(len(r["name"]) for r in rows)
    by_tier = {t: sum(1 for c in cases if group_of(c) == t) for t in GROUPS}
    print(f"{len(cases)} cases from {' '.join(a.cases)}"
          + (f" ({', '.join(f'{n} {t}' for t, n in by_tier.items() if n)})" if any(by_tier.values()) else "")
          + (f", {selection}" if selection else "")
          + f"; models from {reg['file'] or '(no models.toml)'}"
          + (f" + {reg['local_file'].name}" if reg.get("local_file") else ""))
    for r in rows:
        state = f"skip: {r['skip']}" if r["skip"] else (
            f"run  {r['model']}  effort {r['effort'] or '-'}  {len(r['cases'])} cases"
            + (f"  ({r['note']})" if r["note"] else ""))
        print(f"  {r['name']:<{width}}  {state}")
    todo = [r for r in rows if not r["skip"]]
    if a.check:
        return 0
    if not todo:
        raise SystemExit("nothing to run: set a key in .env (see .env.example), or name a model with --models")
    if os.environ.get("CADENV_LOCAL") != "1" and any(not r["agent"] for r in todo):
        # An outside agent runs no code in this repo's sandbox: only the models do.
        from envs.common.sandbox import DOCKER_IMAGE, _docker_ready
        if not _docker_ready():
            raise SystemExit(f"the sandbox image {DOCKER_IMAGE} is not there, or Docker is not running. "
                             f"Start Docker, then: docker build -t {DOCKER_IMAGE} sandbox/  (docs/RUNNING.md)")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = a.out or ROOT / "results" / "bench" / stamp
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "bench.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"started": stamp, "models": []}
    table = prices()
    man.update({"cases_arg": a.cases, "n_cases": len(cases), "rounds": a.rounds, "reps": a.reps,
                "selection": selection or None,
                "case_tiers": {**man.get("case_tiers", {}), **{case_label(c): group_of(c) for c in cases}},
                "case_pairs": {**man.get("case_pairs", {}),
                               **{case_label(c): pair_of(c) for c in cases if pair_of(c)}},
                "models_file": str(reg["file"]) if reg["file"] else None,
                # How the run was priced and measured, frozen now so the
                # leaderboard is the same whenever it is made again (--report);
                # --report --reprice prices it at the table of that day instead.
                "prices_version": man.get("prices_version") or table.get("_version"),
                "fx": man.get("fx") or table.get("_fx"),
                "metrics_version": METRICS_VERSION, "workers": a.workers, "jobs": a.jobs})
    lock = threading.Lock()

    def record(name: str, **fields) -> None:
        with lock:
            entry = next((m for m in man["models"] if m["name"] == name), None)
            if entry is None:
                entry = {"name": name}
                man["models"].append(entry)
            for k, v in fields.items():
                if v is None:
                    entry.pop(k, None)
                else:
                    entry[k] = v
            man_path.write_text(json.dumps(man, indent=1, default=str) + "\n")

    for r in rows:
        m = r["entry"]
        stems = [f"{r['name']}_r{k}" if a.reps > 1 else r["name"] for k in range(a.reps)]
        old = next((x for x in man["models"] if x["name"] == r["name"]), {})
        # A resumed run keeps the prices it started with.
        price, source = ((old["price"], old.get("price_from")) if old.get("price") is not None
                         else price_for(m, table))
        record(r["name"], model=m["model"], effort=r["effort"], price=price, price_from=source,
               price_as=m.get("price_as"), price_model=m.get("price_model"), agent=r["agent"],
               agent_label=r.get("agent_label"), n_cases=len(r["cases"]), files=[f"{s}.json" for s in stems],
               skip=r["skip"], note=r["note"], failed=None)

    live = a.jobs == 1
    print(f"run directory {out}", flush=True)

    def go(r: dict) -> None:
        cases_arg = a.cases if r["cases"] == found else [str(c) for c in r["cases"]]
        fails = []
        with lock:
            runs = list(next(m for m in man["models"] if m["name"] == r["name"]).get("runs") or [])
        for rep in range(a.reps):
            cmd = command(r, out, a, rep, cases_arg)
            t0, began = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if not live:
                print(f"  {r['name']}: started (log {out / (r['name'] + '.log')})", flush=True)
            code = run_one(cmd, out / f"{r['name']}.log", live, r["name"])
            if code:
                fails.append(f"rep {rep} exited {code}")
            # Each harness process's wall time (a --resume run adds its own).
            runs.append({"rep": rep, "started_at": began, "seconds": round(time.time() - t0, 1),
                         "exit": code, **({"resume": True} if a.resume else {})})
            record(r["name"], runs=runs)
            print(f"  {r['name']}: rep {rep} {'done' if not code else f'exited {code}'} "
                  f"in {time.time() - t0:.0f} s", flush=True)
        record(r["name"], failed="; ".join(fails) or None)

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(go, todo))

    print()
    print(write_leaderboard(out), end="")
    print(f"\n{out / 'leaderboard.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
