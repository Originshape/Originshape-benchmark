# Outside agents: your own loop, this benchmark's cases and scorer

`harness/run.py` runs a model inside this repository's episode: our prompt, our sandbox, one
fenced block per reply. Some systems are an agent and not just a model: their own loop, tools,
prompts and CAD kernel. `harness/agent_bridge.py` runs such an agent as a program of its own,
once per case. It gives the agent the task and nothing else, takes back one STEP and a usage
record, and scores the STEP with the same scorer as every other row.

The agent's code never comes into this repository, and its prompts and transcripts are never
read. Only two things cross into the results: the STEP, and the fields of `usage.json` listed
below. Anything else the agent writes stays in a private folder of its own, outside the results.

## Declaring an agent

Add an `[agents.<name>]` table to `models.toml`. For an agent that exists on one machine, add
it to `models.local.toml` instead; that file is git-ignored and laid over `models.toml`. Then
add a `[[models]]` entry whose model is `<name>/<model id>`:

```toml
[agents.myagent]
label = "My agent"
command = ["${MYAGENT_PYTHON}", "${MYAGENT_ROOT}/bench_adapter.py"]   # ${VAR}: from the environment or .env
cwd = "${MYAGENT_ROOT}"
key_env = ["ANTHROPIC_API_KEY"]        # passed to the agent; .env's other keys are not
private_dir = "${MYAGENT_PRIVATE}"     # its transcripts and traces; default ~/.benchcad/agents/<name>
efforts = ["low", "medium", "high"]
bills = "anthropic"                    # its calls are priced at tools/prices.json anthropic/<model id>
timeout_s = 3600

[[models]]
name = "myagent-opus"
model = "myagent/claude-opus-5-5"
effort = "medium"
rounds = 60                            # passed to the agent as --max-turns
args = ["--usd-cap", "5"]              # passed to the agent as they are
```

Then `uv run tools/bench.py --models myagent-opus` runs it beside any other model. The
leaderboard puts it in the same tables and charts, marked ‡. Running a single agent works too:
`uv run python harness/agent_bridge.py --model myagent/claude-opus-5-5 --cases examples/task7`.

## The call

For each case the bridge stages the case's `input/` into a fresh work directory, writes
`task.md`, and runs:

```
<command> --task W/task.md --work W --step W/part.step --usage W/usage.json --private P \
          --model <model id> [--effort E] [--max-turns N] [args...]
```

| | |
|---|---|
| `task.md` | The task in a fixed wording (`agent_bridge.TASK_VERSION`, hashed into each record): build the part as one solid, in mm, axis-aligned, export it to `part.step`. The text of the task's inline inputs follows (T7: `spec.md`). |
| `W` | The work directory: `input/` and `task.md`. The case directory, with the reference answer, is never named. |
| `--step` | Where the answer goes, as one STEP file. Whatever is there when the agent exits is its answer. Without one it has none and scores 0. |
| `--usage` | What it spent, below. |
| `--private` | Where the agent keeps everything else. A file it leaves in `W` is moved here, and its name goes in the record. |
| exit code | 0 after writing `usage.json`, whatever the run did. 2: setup failed (no key, bad path), and the run stops. Anything else without `usage.json` is an error: the case is pending and `--resume` runs it again. |

The bridge's own `timeout_s` stops the agent together with its children. A STEP exported by
then is its answer.

## usage.json: benchcad-agent-usage/1

```json
{
 "schema": "benchcad-agent-usage/1",
 "outcome": "finished | no_answer | error",
 "ended_by": "the agent's own word for how it ended",
 "error": {"kind": "setup | rate_limit | api | network | crash | timeout | refusal", "message": "short"},
 "model": "claude-opus-5-5", "effort": "medium",
 "agent": {"name": "...", "version": "commit", "dirty": false,
           "fingerprint": {"system_prompt": "<digest>", "tools": "<digest>"}},
 "calls": [{"model": "...", "input": 0, "cached": 0, "cache_write": 0, "output": 0,
            "reasoning": null, "seconds": 0.0}],
 "time": {"model": 0.0, "tools": 0.0, "waits": 0.0},
 "work": {"turns": 0, "tool_calls": 0, "tool_errors": 0, "compactions": 0},
 "limits": {"max_turns": 60, "usd_cap": null, "wall_cap_s": null, "output_token_cap": null},
 "reported_cost_usd": null
}
```

- **calls:** one entry per model request. `input` counts cache reads and cache writes, as
  every record here does. A request that failed is `{"failed": true}`, and one whose size is
  unknown is `{"usage_unknown": true}`; either makes the case's cost a lower bound.
- **fingerprint:** digests that tell versions apart, never text.
- **outcome error:** the case is pending (an API or infrastructure failure) and is run again by
  `--resume`. Its spend stays in the run's total. `setup` stops the run.
- Fields not listed here are dropped, and the bridge writes back only the fields it kept.

## What the record says, and what it does not

The record has `harness/run.py`'s shape, so `tools/bench.py` and `tools/core_score.py` read it
unchanged. It adds `agent`, `agent_info` (name, version, fingerprint), `agent_work`,
`agent_limits`, `agent_reported_cost_usd`, `task_version`, `task_sha256` and `private_ref`
(the case's folder under the agent's private directory).

- Its tokens and seconds are the agent's own report (`tokens.source = "agent"`). Nothing here
  meters them. For a metered run, use the Customized harness track in
  [`own_agent/`](../own_agent/README.md).
- Cost is the list price in `tools/prices.json` of the model the row names (`bills`). A run in
  which the agent called more than one model is still priced at that model, and the record lists
  the models (`tokens.models`).
- `sandbox s/case` in the leaderboard is the agent's tool time.
- The agent's limits are its own, and the leaderboard note gives them. They are not this repo's
  60 rounds and 500k output tokens. An agent row compares a system with a system, not a model
  with a model.
