"""Outside agents: [agents.<name>] in models.toml, harness/agent_bridge.py, and
their rows in tools/bench.py.

The agent here is a small script that does what an agent may do wrong: it
leaves files in its work directory and puts fields in usage.json that the
contract does not list. Neither may reach the record. The scorer is replaced
by a stub (the real one is tests/test_part_metric.py's); everything else runs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CADENV_LOCAL", "1")
import harness.run as R                                          # noqa: E402
from harness import agent_bridge, registry                       # noqa: E402
from tools import bench                                          # noqa: E402
from tools.core_score import resolve                             # noqa: E402

CASE = ROOT / "examples/task7/cases/case01"

AGENT = r'''
import argparse, json, pathlib, sys
ap = argparse.ArgumentParser()
for k in ("--task", "--work", "--step", "--usage", "--private", "--model", "--effort", "--max-turns"):
    ap.add_argument(k)
ap.add_argument("--mode", default="answer")
a = ap.parse_args()
work = pathlib.Path(a.work)
task = pathlib.Path(a.task).read_text()
assert "spec.md:" in task and "part.step" in task
assert sorted(p.name for p in work.iterdir()) == ["input", "task.md"], list(work.iterdir())
if a.mode == "setup":
    sys.exit(2)
if a.mode == "crash":
    raise SystemExit(1)
(work / "conversation.json").write_text("the agent's transcript")          # left behind: must be moved
(pathlib.Path(a.private) / "trace.jsonl").write_text("{}")
if a.mode == "answer":
    pathlib.Path(a.step).write_bytes(b"ISO-10303-21; a stand-in STEP")
calls = [{"model": a.model, "input": 1200, "cached": 1000, "cache_write": 100, "output": 300,
          "reasoning": 50, "seconds": 2.5, "prompt": "SECRET PROMPT"},
         {"model": a.model, "input": 1500, "cached": 1200, "cache_write": 0, "output": 200, "seconds": 1.5}]
usage = {"schema": "benchcad-agent-usage/1", "outcome": "error" if a.mode == "api_error" else
         "finished" if a.mode == "answer" else "no_answer",
         "ended_by": "finished", "model": a.model, "effort": a.effort, "calls": calls,
         "agent": {"name": "stub", "version": "abc123", "dirty": False,
                   "fingerprint": {"system_prompt": "d1g35t"}, "system_prompt": "SECRET PROMPT"},
         "time": {"model": 4.0, "tools": 1.0, "waits": 0.0},
         "work": {"turns": 3, "tool_calls": 5, "tool_errors": 0},
         "limits": {"max_turns": int(a.max_turns or 0) or None},
         "playbook": "SECRET PLAYBOOK", "reported_cost_usd": 0.01}
if a.mode == "api_error":
    usage["error"] = {"kind": "api", "message": "overloaded"}
pathlib.Path(a.usage).write_text(json.dumps(usage))
'''


def models(tmp_path: Path, private: Path | None = None, **extra) -> Path:
    script = tmp_path / "agent.py"
    script.write_text(AGENT)
    private = private or tmp_path / "private"
    lines = [f'[agents.stub]\ncommand = ["{sys.executable}", "{script}"]\nkey_env = []\n'
             f'private_dir = "{private}"\nbills = "anthropic"\nefforts = ["low", "medium", "high"]\n']
    for k, v in extra.items():
        lines.append(f"{k} = {json.dumps(v)}\n")
    lines.append('\n[[models]]\nname = "stub-opus"\nmodel = "stub/claude-opus-5-5"\neffort = "medium"\n')
    p = tmp_path / "models.toml"
    p.write_text("".join(lines))
    return p


@pytest.fixture()
def scored(monkeypatch):
    seen = []

    def fake(case, artifact, mode=None):
        seen.append(Path(artifact))
        return {"score": 0.75, "iou_term": 0.7}
    monkeypatch.setattr(R, "score_in_subprocess", fake)
    return seen


def run(tmp_path: Path, mode: str = "answer", *more: str, mf: Path | None = None) -> tuple[int, dict]:
    mf = mf or models(tmp_path)
    out = tmp_path / "out.json"
    code = agent_bridge.main(["--model", "stub/claude-opus-5-5", "--cases", str(CASE), "--out", str(out),
                              "--work", str(tmp_path / "work"), "--models-file", str(mf), "--effort", "medium",
                              "--rounds", "40", *more, "--", "--mode", mode])
    return code, json.loads(out.read_text())


# ── models.toml ────────────────────────────────────────────────────────────

def test_agents_table_is_read_and_checked(tmp_path):
    reg = registry.load(models(tmp_path))
    assert reg["agents"]["stub"]["timeout_s"] == registry.AGENT_TIMEOUT_S
    assert registry.agent_of(reg, "stub/claude-opus-5-5")[2] == "claude-opus-5-5"
    assert registry.agent_of(reg, "anthropic/claude-opus-5-5") is None
    bad = tmp_path / "bad.toml"
    bad.write_text('[agents.x]\ncommand = ["a"]\nprompt = "no"\n')
    with pytest.raises(SystemExit, match="unknown field prompt"):
        registry.load(bad)
    bad.write_text('[agents.x]\ncommand = ["a"]\n[providers.x]\nbase_url = "https://x.example/v1"\n')
    with pytest.raises(SystemExit, match="a provider or an agent, not both"):
        registry.load(bad)


def test_local_models_file_is_laid_over_the_default_only(tmp_path, monkeypatch):
    base, local = tmp_path / "models.toml", tmp_path / "models.local.toml"
    base.write_text('[[models]]\nname = "a"\nmodel = "mock/oracle"\n')
    local.write_text('[agents.mine]\ncommand = ["x"]\n[[models]]\nname = "b"\nmodel = "mine/m"\n')
    monkeypatch.setattr(registry, "MODELS_FILE", base)
    monkeypatch.setattr(registry, "LOCAL_MODELS_FILE", local)
    monkeypatch.delenv(registry.MODELS_FILE_ENV, raising=False)
    monkeypatch.setenv(registry.NO_DOTENV, "0")
    reg = registry.load()
    assert [m["name"] for m in reg["models"]] == ["a", "b"] and "mine" in reg["agents"]
    assert registry.load(base)["agents"] == {}                   # a file named: no overlay
    monkeypatch.setenv(registry.NO_DOTENV, "1")                  # the test suite's setting
    assert registry.load()["agents"] == {}


def test_expand_names_what_is_missing():
    assert registry.expand("${HOME}/x", {"HOME": "/h"}) == ("/h/x", [])
    assert registry.expand("${NOPE}/x", {})[1] == ["NOPE"]


# ── the bridge ─────────────────────────────────────────────────────────────

def test_an_answer_is_scored_and_only_listed_fields_cross(tmp_path, scored):
    code, data = run(tmp_path)
    assert code == 0
    rec = data["cases"][0]
    assert resolve(rec) == ("scored", 0.75, "")
    assert rec["submitted"] and rec["ended_by"] == "finished" and rec["rounds_played"] == 3
    assert scored == [Path(rec["step"])]
    # the work directory holds the inputs, the task, the answer and the filtered usage: nothing else
    work = Path(rec["step"]).parent
    assert sorted(str(p.relative_to(work)) for p in work.rglob("*")) == [
        "input", "input/spec.md", "part.step", "task.md", "usage.json"]
    assert rec["work_moved_to_private"] == ["conversation.json"]
    private = tmp_path / "private" / rec["private_ref"]
    assert (private / "_left_in_work" / "conversation.json").exists() and (private / "trace.jsonl").exists()
    text = json.dumps(data) + (work / "usage.json").read_text()
    assert "SECRET" not in text
    assert rec["agent_info"] == {"name": "stub", "version": "abc123", "dirty": False,
                                 "fingerprint": {"system_prompt": "d1g35t"}}
    # tokens and seconds in harness/run.py's form: input counts the cache, as every row does
    t = rec["tokens"]
    assert (t["input"], t["cached"], t["cache_write"], t["output"], t["calls"]) == (2700, 2200, 100, 500, 2)
    assert t["source"] == "agent" and t["per_call"][0]["model"] == "claude-opus-5-5"
    assert rec["time"]["model"] == 4.0 and rec["time"]["sandbox"] == 1.0
    assert rec["agent_limits"]["max_turns"] == 40
    assert rec["gt_sha256"] and rec["inputs_sha256"] and rec["task_version"] == agent_bridge.TASK_VERSION


def test_no_step_is_no_answer(tmp_path, scored):
    _, data = run(tmp_path, "no_step")
    rec = data["cases"][0]
    assert resolve(rec)[:2] == ("no_submission", 0.0) and scored == []


def test_an_api_error_is_pending_and_resume_runs_it_again(tmp_path, scored):
    mf = models(tmp_path)
    _, data = run(tmp_path, "api_error", mf=mf)
    rec = data["cases"][0]
    assert resolve(rec)[0] == "pending" and rec["error"] == "AgentError: api: overloaded"
    _, data = run(tmp_path, "answer", "--resume", mf=mf)
    rec = data["cases"][0]
    assert resolve(rec)[0] == "scored"
    assert rec["prior_attempts"][0]["tokens"]["output"] == 500     # its spend stays in the run's


def test_a_crash_is_pending(tmp_path, scored):
    _, data = run(tmp_path, "crash")
    assert data["cases"][0]["error"].startswith("AgentFailed: exited 1")


def test_a_setup_failure_stops_the_run(tmp_path, scored):
    code, data = run(tmp_path, "setup")
    assert code == 2 and data["cases"][0]["error"].startswith("SetupError")


def test_private_dir_may_not_be_in_the_repo(tmp_path):
    mf = models(tmp_path, private=ROOT / "results" / "agent-private")
    with pytest.raises(SystemExit, match="inside this repository"):
        run(tmp_path, mf=mf)


def test_read_usage_refuses_another_schema(tmp_path):
    p = tmp_path / "usage.json"
    p.write_text(json.dumps({"schema": "x", "outcome": "finished"}))
    assert agent_bridge.read_usage(p)[0] is None
    assert agent_bridge.read_usage(tmp_path / "none.json") == (None, "no usage.json")


# ── tools/bench.py ─────────────────────────────────────────────────────────

def test_bench_plans_runs_and_prices_an_agent_row(tmp_path, monkeypatch):
    reg = R.load_registry(models(tmp_path))
    row = bench.plan(reg, ["stub-opus"], [CASE], None, R)[0]
    assert row["agent"] == "stub" and row["skip"] is None and row["effort"] == "medium"
    assert row["entry"]["price_model"] == "anthropic/claude-opus-5-5"
    price, source = bench.price_for(row["entry"], {"anthropic/claude-opus-5-5": {"input": 4.0, "output": 20.0}})
    assert price["input"] == 4.0 and "anthropic/claude-opus-5-5" in source

    class A:
        reps, workers, rounds, models_file, resume = 1, 2, None, None, False
    row["entry"] = {**row["entry"], "args": ["--usd-cap", "5"]}
    cmd = bench.command(row, tmp_path, A, 0, [str(CASE)])
    assert cmd[1].endswith("harness/agent_bridge.py") and cmd[-3:] == ["--", "--usd-cap", "5"]
    # an effort the agent does not take, and a key it needs that is not set, are reasons not to run
    assert "takes low, medium, high" in bench.plan(reg, ["stub-opus"], [CASE], "max", R)[0]["skip"]
    reg["agents"]["stub"] = {**reg["agents"]["stub"], "key_env": ("BENCHCAD_TEST_UNSET_KEY",)}
    monkeypatch.delenv("BENCHCAD_TEST_UNSET_KEY", raising=False)
    assert "BENCHCAD_TEST_UNSET_KEY" in bench.plan(reg, ["stub-opus"], [CASE], None, R)[0]["skip"]


def test_run_py_sends_an_agent_to_the_bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", "stub/claude-opus-5-5", "--cases", str(CASE),
                                      "--models-file", str(models(tmp_path))])
    with pytest.raises(SystemExit, match="agent_bridge.py"):
        R.main()
