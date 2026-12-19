#!/usr/bin/env python
"""Run an outside agent over BenchCAD cases, and score what it builds.

    uv run python harness/agent_bridge.py --model <agent>/<model id> --cases examples/task7 --out run.json
    uv run tools/bench.py --models <name>      # a [[models]] entry whose model is <agent>/<model id>

harness/run.py runs a model inside this repo's episode: its prompt, its
sandbox, its one-block-per-reply loop. An outside agent brings its own loop,
tools and prompts. It is declared as [agents.<name>] in models.toml, or in the
git-ignored models.local.toml when it lives on one machine, and is called once
per case as a program of its own: it is given the task and nothing more, and
hands back one STEP and what it spent. docs/AGENTS.md is the contract.

What crosses from the agent into this repo is fixed here, not by the agent:
the STEP at --step, and the usage.json fields read_usage() lists. Everything
else the agent writes belongs in --private, outside this repo's results; a
file it leaves in the work directory is moved there and named in the record.
Its code, prompts and transcripts are never read.

The answer is scored by harness/run.py's scorer in a child process
(score_in_subprocess), and the record has run.py's shape, so tools/bench.py
and tools/core_score.py read it unchanged: no STEP is no_submission (0); an
API or infrastructure error is pending (run it again with --resume); a setup
error stops the run before more cases fail the same way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import registry                                     # noqa: E402

BRIDGE_VERSION = "agent-bridge-1 (2026-12-13)"
USAGE_SCHEMA = "benchcad-agent-usage/1"
# The wording every agent is given for a part task (task_text). A change to it
# is a new version: the records say which one they were asked with.
TASK_VERSION = "agent-part-1"
STEP_NAME, USAGE_NAME, TASK_NAME = "part.step", "usage.json", "task.md"
OUTCOMES = ("finished", "no_answer", "error")
ERROR_KINDS = ("setup", "rate_limit", "api", "network", "crash", "timeout", "refusal")
# Exit code an agent uses for a setup problem (missing key, bad path): the run
# stops, since every case would fail the same way.
SETUP_EXIT = 2
# Taken out of the agent's environment: this interpreter's and this repo's
# settings, which would point the agent's own Python at the wrong packages.
ENV_DROP = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__", "CADENV_LOCAL",
            "CADENV_DOCKER_IMAGE", "CADENV_MAX_EXECS")


class SetupError(SystemExit):
    """The agent cannot run here at all."""


class SkipCase(Exception):
    """A case this bridge does not hand to an agent (its task kind)."""


def _R():
    import harness.run as R
    return R


# ── the task ───────────────────────────────────────────────────────────────

def task_text(case: Path, staged: Path) -> str:
    """What the agent is asked, for one case: TASK_VERSION's wording, then the
    text of the task's inline inputs (task.toml [task] inline), as the first
    message of harness/run.py's episode carries them."""
    from envs.common.score_case import load_task
    task = load_task(case) or {}
    t = task.get("task") or {}
    if t.get("kind") != "part":
        raise SkipCase(f"task kind {t.get('kind')!r}: the bridge hands an agent part tasks only (one STEP)")
    inline = [n for n in t.get("inline", []) if (staged / "input" / n).is_file()]
    files = sorted(str(f.relative_to(staged)) for f in (staged / "input").rglob("*") if f.is_file())
    text_only = t.get("given") == "text_spec"
    lines = [f"Build the part described {'below' if inline else 'by your inputs'} as one solid, to the "
             f"specified dimensions, axis-aligned, and export it as a STEP file named {STEP_NAME} in "
             f"your work folder.",
             "",
             "- Units are millimetres.",
             "- One solid. Only the STEP is scored; nothing else you write is read.",
             ("- There is no scan, drawing or image: the text below is all you are given."
              if text_only else f"- Your inputs: {', '.join(files)} (in your work folder)."),
             f"- {STEP_NAME} as it stands when you stop is your answer."]
    if inline:
        lines += [""] + ["\n\n".join(f"{n}:\n\n{(staged / 'input' / n).read_text(encoding='utf-8').strip()}"
                                     for n in inline)]
    return "\n".join(lines) + "\n"


# ── what the agent reports ─────────────────────────────────────────────────

def _num(v, integer: bool = False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        return None
    return int(v) if integer else float(v)


def _str(v, n: int) -> str | None:
    return v[:n] if isinstance(v, str) and v else None


def read_usage(path: Path) -> tuple[dict | None, str | None]:
    """(usage, None), keeping only the fields listed here, or (None, why not).
    A field the agent adds that is not listed never reaches the record."""
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return None, f"no {USAGE_NAME}"
    except (OSError, ValueError) as e:
        return None, f"{USAGE_NAME} unreadable ({type(e).__name__})"
    if not isinstance(raw, dict) or raw.get("schema") != USAGE_SCHEMA:
        return None, f"{USAGE_NAME}: schema is not {USAGE_SCHEMA}"
    if raw.get("outcome") not in OUTCOMES:
        return None, f"{USAGE_NAME}: outcome is one of {', '.join(OUTCOMES)}"
    out: dict = {"schema": USAGE_SCHEMA, "outcome": raw["outcome"], "ended_by": _str(raw.get("ended_by"), 40),
                 "model": _str(raw.get("model"), 80), "effort": _str(raw.get("effort"), 20)}
    a = raw.get("agent") if isinstance(raw.get("agent"), dict) else {}
    fp = a.get("fingerprint") if isinstance(a.get("fingerprint"), dict) else {}
    out["agent"] = {"name": _str(a.get("name"), 80), "version": _str(a.get("version"), 64),
                    "dirty": a.get("dirty") if isinstance(a.get("dirty"), bool) else None,
                    # opaque digests of the agent's prompts and tools, never their text
                    "fingerprint": {k[:40]: v[:128] for k, v in list(fp.items())[:16]
                                    if isinstance(k, str) and isinstance(v, str)}}
    e = raw.get("error")
    if raw["outcome"] == "error":
        e = e if isinstance(e, dict) else {}
        kind = e.get("kind") if e.get("kind") in ERROR_KINDS else "crash"
        out["error"] = {"kind": kind, "message": _str(e.get("message"), 300) or ""}
    calls = []
    for c in raw.get("calls") or []:
        if not isinstance(c, dict):
            continue
        x: dict = {"model": _str(c.get("model"), 80), "seconds": _num(c.get("seconds"))}
        if c.get("failed") is True:
            x["failed"] = True
        elif c.get("usage_unknown") is True or _num(c.get("output"), True) is None:
            x["usage_unknown"] = True
        else:
            for k in ("input", "cached", "cache_write", "output"):
                x[k] = _num(c.get(k), True) or 0
            x["reasoning"] = _num(c.get("reasoning"), True)
        calls.append(x)
    out["calls"] = calls
    t = raw.get("time") if isinstance(raw.get("time"), dict) else {}
    out["time"] = {k: _num(t.get(k)) for k in ("model", "tools", "waits")}
    w = raw.get("work") if isinstance(raw.get("work"), dict) else {}
    out["work"] = {k: _num(w.get(k), True) for k in ("turns", "tool_calls", "tool_errors", "compactions")}
    lim = raw.get("limits") if isinstance(raw.get("limits"), dict) else {}
    out["limits"] = {k: _num(lim.get(k), k in ("max_turns", "output_token_cap"))
                     for k in ("max_turns", "usd_cap", "wall_cap_s", "output_token_cap")}
    out["reported_cost_usd"] = _num(raw.get("reported_cost_usd"))
    return out, None


def harness_usage(usage: dict | None) -> list[dict]:
    """The calls in harness/run.py's internal form, for its tokens_record and
    time_record: one definition of tokens and seconds for every row."""
    if usage is None:
        return [{"usage_unknown": True}]
    out = []
    for c in usage["calls"]:
        if c.get("failed"):
            u = {"failed": True}
        elif c.get("usage_unknown"):
            u = {"usage_unknown": True}
        else:
            u = {"input_tokens": c["input"], "cached_tokens": c["cached"], "output_tokens": c["output"],
                 "cache_write_tokens": c["cache_write"], "reasoning_tokens": c["reasoning"]}
        if c.get("seconds") is not None:
            u["seconds"] = c["seconds"]
        out.append(u)
    return out


# ── one case ───────────────────────────────────────────────────────────────

def agent_env(key_env: tuple, from_dotenv: list[str]) -> dict:
    """The agent's environment: this one without ENV_DROP, and without the
    keys .env supplied that the agent does not declare in key_env."""
    env = {k: v for k, v in os.environ.items() if k not in ENV_DROP}
    for k in from_dotenv:
        if k not in key_env:
            env.pop(k, None)
    return env


def tidy(work: Path, staged: set[str], private: Path) -> list[str]:
    """Move whatever the agent left in the work directory, other than the
    staged inputs, the task, the STEP and usage.json, into its private
    directory. The names moved."""
    keep = {TASK_NAME, STEP_NAME, USAGE_NAME}
    moved = []
    for p in sorted(work.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        rel = str(p.relative_to(work))
        if rel in keep or rel in staged or rel == "input" or not p.exists():
            continue
        if p.is_dir() and any(p.iterdir()):
            continue
        dest = private / "_left_in_work" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))
        moved.append(rel)
    return sorted(moved)


def run_agent(cmd: list[str], cwd: str, env: dict, log: Path, timeout_s: float) -> int | str:
    """The agent's exit code, or "timeout" when it was stopped (with all its
    children: it runs in a session of its own)."""
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            return p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    p.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    continue
            return "timeout"


class Bridge:
    def __init__(self, a, agent_name: str, agent: dict, model_id: str, work_root: Path,
                 private_root: Path, from_dotenv: list[str], rev: str | None, stamp: str):
        self.a, self.name, self.agent, self.model_id = a, agent_name, agent, model_id
        self.work_root, self.private_root, self.rev, self.stamp = work_root, private_root, rev, stamp
        self.from_dotenv = from_dotenv
        self.score_gate = threading.Semaphore(max(1, a.score_workers))
        self.stop = threading.Event()

    def command(self, work: Path, private: Path) -> tuple[list[str], str]:
        cmd = [registry.expand(c)[0] for c in self.agent["command"]]
        cwd = registry.expand(self.agent["cwd"])[0] if self.agent.get("cwd") else str(ROOT)
        cmd += ["--task", str(work / TASK_NAME), "--work", str(work), "--step", str(work / STEP_NAME),
                "--usage", str(work / USAGE_NAME), "--private", str(private), "--model", self.model_id]
        if self.a.effort:
            cmd += ["--effort", self.a.effort]
        if self.a.rounds:
            cmd += ["--max-turns", str(self.a.rounds)]
        return cmd + list(self.a.agent_args), cwd

    def record(self, case: Path) -> dict:
        R = _R()
        a = self.a
        rec = {"case": str(case), "case_id": case.name, "model": a.model, "provider": self.name,
               "agent": self.name, "rounds": a.rounds, "token_budget": None, "effort": a.effort,
               "task_budget": None, "rep": a.rep, "harness_version": R.HARNESS_VERSION,
               "harness_commit": self.rev, "bridge_version": BRIDGE_VERSION, "task_version": TASK_VERSION,
               "started_at": R.utc_now()}
        gt = case / "gt/gt.step"
        rec["gt_sha256"] = R.sha256(gt) if gt.exists() else None
        rec["inputs_sha256"] = R.inputs_sha256(case)
        return rec

    def run_case(self, case: Path) -> dict:
        R = _R()
        rec = self.record(case)
        t0 = time.time()
        usage, ran = None, False
        try:
            work = R.episode_dir(self.work_root, self.a.rep, self.a.effort, case)
            private = self.private_root / work.name
            for d in (work, private):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
            if (case / "input").is_dir():
                shutil.copytree(case / "input", work / "input")
            else:
                (work / "input").mkdir()
            staged = {str(p.relative_to(work)) for p in (work / "input").rglob("*")}
            text = task_text(case, work)
            (work / TASK_NAME).write_text(text)
            rec["task_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            rec["private_ref"] = f"{self.stamp}/{work.name}"     # under the agent's private_dir
            cmd, cwd = self.command(work, private)
            code = run_agent(cmd, cwd, agent_env(self.agent["key_env"], self.from_dotenv),
                             private / "agent.log", self.agent["timeout_s"] if self.a.timeout is None
                             else self.a.timeout)
            ran = True
            rec["agent_exit"] = code
            usage, why = read_usage(work / USAGE_NAME)
            if (work / USAGE_NAME).exists():
                shutil.move(str(work / USAGE_NAME), str(private / "usage.as_written.json"))
            if usage is not None:
                (work / USAGE_NAME).write_text(json.dumps(usage, indent=1) + "\n")
            moved = tidy(work, staged, private)
            if moved:
                rec["work_moved_to_private"] = moved[:50]
            step = work / STEP_NAME
            if usage is not None:
                rec["agent_info"] = usage["agent"]
                rec["agent_model"] = usage["model"]
                rec["agent_work"] = usage["work"]
                rec["agent_limits"] = usage["limits"]
                rec["agent_reported_cost_usd"] = usage["reported_cost_usd"]
                rec["ended_by"] = usage["ended_by"] or usage["outcome"]
                if usage["work"].get("turns") is not None:
                    rec["rounds_played"] = usage["work"]["turns"]
            if code == "timeout":
                # Its time ran out: the STEP it had exported by then is its answer, as a
                # submission is in harness/run.py; without one it has none.
                rec["ended_by"] = "timeout"
            elif usage is None:
                if code == SETUP_EXIT:
                    raise SetupError(f"{self.name}: the agent could not start (exit {code}, {why}); "
                                     f"its log: {private / 'agent.log'}")
                raise RuntimeError(f"AgentFailed: exited {code}, {why}")
            elif usage["outcome"] == "error":
                err = usage["error"]
                if err["kind"] == "setup":
                    raise SetupError(f"{self.name}: setup: {err['message']} (its log: {private / 'agent.log'})")
                raise RuntimeError(f"AgentError: {err['kind']}: {err['message']}")
            rec["submitted"] = step.is_file() and step.stat().st_size > 0
            rec["step"] = str(step) if rec["submitted"] else None
            rec["artifact_sha256_of"], rec["artifact_sha256"] = (
                R.artifact_sha256(str(step)) if rec["submitted"] else None) or (None, None)
            rec["artifact"] = "step" if rec["submitted"] else None
        except SkipCase as e:
            rec["skipped"] = str(e)
        except SetupError as e:
            rec["error"] = f"SetupError: {e}"
            self.stop.set()
        except Exception as e:                                   # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}" if not str(e).startswith("Agent") else str(e)
            rec["traceback"] = traceback.format_exc()[-2000:]
        rec["seconds"] = round(time.time() - t0, 1)
        rec["finished_at"] = R.utc_now()
        calls = harness_usage(usage) if ran else []         # an agent that never ran spent nothing
        rec["tokens"] = R.tokens_record(calls)
        rec["tokens"]["source"] = "agent"          # as the agent reported them, not metered here
        if usage is not None:
            for pc, c in zip(rec["tokens"]["per_call"], usage["calls"]):
                if c.get("model"):
                    pc["model"] = c["model"]
            models = sorted({c["model"] for c in usage["calls"] if c.get("model")})
            if len(models) > 1:
                rec["tokens"]["models"] = models   # priced at the row's model all the same (see docs/AGENTS.md)
        t = (usage or {}).get("time") or {}
        waits = {"rate_limit_wait_s": t.get("waits") or 0.0, "backoff_s": 0.0}
        rec["time"] = R.time_record(rec["seconds"], calls, waits,
                                    {"exec_seconds": t.get("tools"), "exec_wait_seconds": 0.0}
                                    if t.get("tools") is not None else {})
        rec["waits"] = waits
        return rec

    def score(self, case: Path, rec: dict) -> dict:
        """harness/run.py's scorer, in its child process."""
        R = _R()
        if "error" in rec or "skipped" in rec:
            return rec
        t0 = time.time()
        try:
            if rec.get("step"):
                chk = R.check_artifact(rec, Path(rec["step"]))
                if chk["status"] != "verified":
                    raise RuntimeError(f"the answer changed between its run and its score: {chk['why']}")
                with self.score_gate:
                    rec["score_harness_commit"] = self.rev
                    rec["score"] = R.score_in_subprocess(case, Path(rec["step"]))
            else:
                rec["score"] = None
        except Exception as e:                                   # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-2000:]
            rec["score_error"] = True                            # --resume scores it again, never re-runs it
        rec["seconds_score"] = round(time.time() - t0, 1)
        return rec


# ── the run ────────────────────────────────────────────────────────────────

def check_agent(name: str, agent: dict, environ=None) -> str | None:
    """None when the agent can be started here, else why not (never a value)."""
    environ = os.environ if environ is None else environ
    missing = []
    for v in agent["command"] + [agent.get("cwd") or "", agent.get("private_dir") or ""]:
        missing += registry.expand(v, environ)[1]
    missing += [k for k in agent["key_env"] if not environ.get(k)]
    if missing:
        return f"set {', '.join(dict.fromkeys(missing))} (in .env or the environment)"
    exe = registry.expand(agent["command"][0], environ)[0]
    if os.sep in exe and not os.access(exe, os.X_OK):
        return f"[agents.{name}] command: {exe} is not an executable file"
    if agent.get("cwd") and not Path(registry.expand(agent["cwd"], environ)[0]).is_dir():
        return f"[agents.{name}] cwd: no such directory"
    return None


def private_root_of(name: str, agent: dict) -> Path:
    base = registry.expand(agent["private_dir"])[0] if agent.get("private_dir") else str(
        Path.home() / ".benchcad" / "agents" / name)
    root = Path(base).resolve()
    if root == ROOT or ROOT in root.parents:
        raise SystemExit(f"[agents.{name}] private_dir {root} is inside this repository; the agent's own "
                         f"files (transcripts, traces) must stay out of it: name a directory elsewhere")
    return root


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    agent_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, agent_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description="Run an outside agent ([agents.<name>] in models.toml) over cases.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="<agent>/<model id>, e.g. myagent/claude-opus-5-5")
    ap.add_argument("--cases", nargs="+", default=["examples/task7"], help="case dirs or trees")
    ap.add_argument("--out", type=Path, default=None, help="the results file (default results/<model>_<time>.json)")
    ap.add_argument("--work", type=Path, default=None, help="the work root (default ~/cad-agent-work/run_...)")
    ap.add_argument("--models-file", default=None, help="default: models.toml (+ models.local.toml)")
    ap.add_argument("--effort", default=None, help="passed to the agent as --effort")
    ap.add_argument("--rounds", type=int, default=None, help="passed to the agent as --max-turns")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="cases at once (default 1)")
    ap.add_argument("--score-workers", type=int, default=1, help="scores at once (default 1)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="wall seconds per case (default: the agent's timeout_s)")
    ap.add_argument("--resume", action="store_true", help="keep the finished cases of --out; run the rest")
    ap.add_argument("--check", action="store_true", help="say whether the agent can run; run nothing")
    a = ap.parse_args(argv)
    a.agent_args = agent_args

    from_dotenv = registry.load_env_file()
    R = _R()
    reg = R.load_registry(a.models_file)
    found = registry.agent_of(reg, a.model)
    if not found:
        raise SystemExit(f"--model {a.model}: no [agents.<name>] for {a.model.split('/')[0]!r} in "
                         f"{reg['file'] or 'models.toml'}" + (f" or {reg['local_file']}" if reg.get("local_file") else "")
                         + "; a provider's model runs with harness/run.py")
    name, agent, model_id = found
    if agent.get("efforts") and a.effort and a.effort not in agent["efforts"]:
        raise SystemExit(f"--effort {a.effort}: {name} takes {', '.join(agent['efforts'])}")
    why = check_agent(name, agent)
    if why:
        raise SystemExit(f"{name}: {why}")
    if a.check:
        print(f"{name}: ready")
        return 0
    cases = sorted({c for s in a.cases for c in R.discover(s)})
    if not cases:
        raise SystemExit(f"--cases {' '.join(a.cases)}: no cases found")
    if not agent["images"]:
        from envs.common.episode import shows_images
        shown = [c for c in cases if shows_images(c)]
        if shown:
            raise SystemExit(f"{name} reads no images ([agents.{name}] images), and {len(shown)} of these cases "
                             f"show images, {shown[0]} first")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev = R.harness_rev()
    work_root, out_path = R.work_paths(a.work, a.out, a.model, a.effort, a.rep, stamp)
    # The agent runs in a directory of its own (its cwd): every path it is given is absolute.
    work_root = Path(work_root).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_lock = R.claim_work_root(work_root)                     # held until the run ends
    try:
        return _run(a, R, name, agent, model_id, cases, work_root, out_path, from_dotenv, rev, stamp)
    finally:
        work_lock.close()


def _run(a, R, name: str, agent: dict, model_id: str, cases: list, work_root: Path, out_path: Path,
         from_dotenv: list[str], rev: str | None, stamp: str) -> int:
    kept: dict[str, dict] = {}
    others: dict[str, dict] = {}
    retry: dict[str, dict] = {}
    rescore: dict[str, dict] = {}
    if a.resume and out_path.exists():
        prior = json.loads(out_path.read_text())
        scope = {str(c) for c in cases}
        others = {r["case"]: r for r in prior.get("cases", []) if r["case"] not in scope}
        kept = {r["case"]: r for r in prior.get("cases", []) if r["case"] in scope and R._done(r)}
        rescore = {r["case"]: r for r in prior.get("cases", []) if r["case"] in scope and R._rescore_only(r)}
        retry = {r["case"]: r for r in prior.get("cases", [])
                 if r["case"] in scope and r["case"] not in kept and r["case"] not in rescore}
        stamp = prior.get("started", stamp)
    private_root = private_root_of(name, agent) / stamp
    private_root.mkdir(parents=True, exist_ok=True)
    bridge = Bridge(a, name, agent, model_id, work_root, private_root, from_dotenv, rev, stamp)
    todo = [c for c in cases if str(c) not in kept and str(c) not in rescore]
    print(f"agent {name} ({agent.get('label') or name})  model {model_id}  cases {len(cases)}  "
          f"effort {a.effort or '(its default)'}  max-turns {a.rounds or '(its default)'}  rep {a.rep}  "
          f"workers {a.workers}" + (f"  resume: {len(kept)} kept, {len(rescore)} to re-score, {len(todo)} to run"
                                    if a.resume else ""), flush=True)
    print(f"private files: {private_root}", flush=True)
    records: dict[str, dict] = dict(kept)
    lock = threading.Lock()

    def write() -> None:
        rows = {**others, **{str(c): records[str(c)] for c in cases if str(c) in records}}
        out_path.write_text(json.dumps(
            {"harness_version": R.HARNESS_VERSION, "model": a.model, "provider": name, "agent": name,
             "agent_label": agent.get("label") or name, "bridge_version": BRIDGE_VERSION,
             "task_version": TASK_VERSION, "rounds": a.rounds, "token_budget": None, "effort": a.effort,
             "task_budget": None, "rep": a.rep, "started": stamp,
             "cases": [rows[k] for k in sorted(rows, key=Path)]}, indent=1, default=str) + "\n")

    done = [0]

    def finish(case: Path, rec: dict) -> None:
        old = retry.get(str(case))
        if old is not None:
            rec["prior_attempts"] = list(old.get("prior_attempts") or []) + [
                {k: old[k] for k in ("started_at", "finished_at", "seconds", "error", "tokens", "time", "waits")
                 if old.get(k) is not None}]
        with lock:
            records[str(case)] = rec
            done[0] += 1
            write()
        s = rec.get("score") or {}
        state = (rec.get("error") or rec.get("skipped") or
                 (f"score {s['score']:.4f}" if isinstance(s.get("score"), (int, float)) else "no answer"))
        print(f"[{done[0]}/{len(todo) + len(rescore)}] {case.name}  {state}  "
              f"{rec.get('seconds', 0):.0f} s  {rec.get('ended_by') or ''}", flush=True)

    def one(case: Path) -> None:
        if bridge.stop.is_set():
            return
        finish(case, bridge.score(case, bridge.run_case(case)))

    def again(case: Path) -> None:
        rec = dict(rescore[str(case)])
        for k in ("error", "traceback", "score_error", "memory_budget_exceeded", "pending_score", "score"):
            rec.pop(k, None)
        finish(case, bridge.score(case, rec))

    write()
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        list(pool.map(again, [c for c in cases if str(c) in rescore]))
        list(pool.map(one, todo))
    write()
    print(f"results {out_path}", flush=True)
    if bridge.stop.is_set():
        print(f"stopped: {name} could not run (see the SetupError in {out_path})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
