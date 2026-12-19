# Running the harness: reference

The detailed reference behind `tools/run_core.sh`. For a Core score, the README's one command is all you need.

Six CAD reconstruction tasks with executable scorers, and nine development
samples. A model works in a sandboxed directory, one Python program per round,
and hands in geometry (or a netlist); the scorer compares it with the reference
by voxels, surfaces and renders. No LLM judge anywhere.

| task | the model gets | it hands in | headline |
|---|---|---|---|
| T1 | one part drawing: the sheet as PNG, with legible tiles of it on disk to open on demand | the part, a CadQuery solid | `part_v1`, orientation free |
| T2 | every part as STEP + the assembly drawing (sheet shown, tiles on disk) + `bom.json` | the assembly: the supplied parts placed | `asm_v1` |
| T3 | four rendered views of a part, no 3-D | the part | `part_v1`, orientation pinned |
| T4 | four views of a mechanism + two sheets per part (alone / in place), no 3-D | every part **and** the assembly | `avg_part × asm_v1` |
| T5 | five part drawings + sixteen supplied STEPs + the assembly drawing | the five parts **and** the assembly | `avg_part × asm_v1` |
| T6 | six renders of an assembled PCB | the terminal-net graph | `ecad_v2` |
| T7 | a written specification (`spec.md`, also in the first message); no image is shown, not even the PNGs its own code writes | the part | `part_v1`, orientation free; `volume_ratio` / `extent_ratios` beside it. A separate track, not in Core |

`part_v1 = 0.5 iou_term + 0.3 surf_f1 + 0.2 pix_fg`; `asm_v1` is a per-part-type
leave-one-out voxel IoU gain; `avg_part` is `part_v1` of each submitted part against
its reference part. Every term and every headline is in [0, 1]. `docs/METRICS.md`
defines them; `docs/CASE_FORMAT.md` defines a case and a submission; each task's
prompt is `envs/<task>/TASK.md`.

## Requirements

- Python 3.12 via [uv](https://docs.astral.sh/uv/) (`uv sync` installs cadquery, OCP, vtk, ...).
- Docker for the sandbox the model's code runs in (on macOS: Docker Desktop or
  colima with a few GB). The image is built once from `sandbox/` and tagged for the
  machine, `benchcad-sandbox:arm64` on ARM (Apple silicon) and `benchcad-sandbox:amd64`
  on x86, which is the tag the harness looks for; another tag works through
  `CADENV_DOCKER_IMAGE`. Without Docker,
  `CADENV_LOCAL=1` runs the model's code as a plain subprocess — fine for a look,
  not for a run you report.
- Docker on Linux: `curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER`,
  then log in again (on a freshly booted box, apt may hold its lock for a minute). The
  scorers also need `libgl1` (`sudo apt-get install -y libgl1`); `run_core.sh` installs it
  when it can.
- An API key for the provider you run: `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`,
  `OPENAI_API_KEY`, `GEMINI_API_KEY` or `XAI_API_KEY`.

```sh
uv sync --group harness --group dev
docker build -t benchcad-sandbox:arm64 sandbox/     # :amd64 on x86; no network inside, 2 GB, 1 CPU
```

## Score in one command

The nine development samples are in `examples/` -- `examples/task1` ...
`examples/task6`, one or two cases each -- and a first run points there:

```sh
export OPENAI_API_KEY=...             # or ANTHROPIC_API_KEY
uv run python harness/run.py --model openai/gpt-6-astra --cases examples --out results/astra.json
uv run python harness/run.py --model anthropic/claude-opus-5 --cases examples --out results/opus5.json
uv run python tools/summarize.py results/astra.json results/opus5.json
```

`--cases` takes any directory and finds every case under it, so `examples` is
all nine samples, `examples/task3` one task, `examples/task3/cases/case1` one
case, and a path into your own case tree works the same way. The defaults are
the benchmark's contract: **60 rounds and 500k output tokens per case** (thinking included; 40
rounds and 500k from 2026-10-16, 30 rounds and no token budget before; `--rounds` / `--token-budget`
change them) at the
provider's top effort (`--effort` changes it), no cap on a reply (the model's
own maximum output; `--max-tokens` sets one), every image the episode produced
kept in the conversation, the observation text limited the way Terminus 2
limits it (10,000 bytes, first and last halves), and context summarised the way
Terminus 2 summarises it when the model's window fills. An episode ends when
the model submits, or with no answer when its rounds or budget run out (the prompt says such a
case scores 0) -- nothing is
asked on its behalf. The token budget ends the episode once its calls have
used that many output tokens, thinking included, input not counted, nor a
reply the harness threw away and asked again for (checked between calls, never
inside one; every observation shows what is left);
`--token-budget 0` runs with none. The run writes one JSON with a record per case (headline
`score`, the diagnostic columns, and the case's tokens and time: see
[What a record says about cost and time](#what-a-record-says-about-cost-and-time)), and `work/<run>/` keeps
every case's working directory and transcript; `summarize.py` prints the
per-case table, the mean per task and the mean of the task means, with the
count of scored cases next to every mean.

`--effort` follows the model: OpenAI takes `none | low | medium | high | xhigh | max`
(`reasoning.effort` on the Responses API, which is what OpenAI's own endpoint
is spoken through; `max` needs the openai SDK 3.x the lock file pins), Anthropic
`none | low | medium | high | xhigh | max` (`none` is thinking disabled; the rest
is `output_config.effort` with adaptive thinking), OpenRouter `none | low |
medium | high` (`reasoning.effort` on `/chat/completions`, which the gateways
keep). A level the provider does not have is refused at startup, and with no
`--effort` the run uses the provider's top level (`max` on both first-party
endpoints), prints it and records it in the results. A reply's ceiling is
128k tokens on both first-party endpoints, thinking included (gpt-6-astra's
maximum and the Claude 5 family's; Anthropic's read from the Models API);
`--max-tokens` sets a lower one. That ceiling covers the thinking and the answer
together, and at high effort the thinking can use all of it -- the reply then
stops at `max_tokens` with no answer, the round is lost to the episode's nudge,
and the record counts it (`tokens.truncated_replies`). `--task-budget N`
(Anthropic only; `output_config.task_budget`, the task-budgets beta) shows the
model a countdown of N tokens for the reply it is writing, thinking included,
so it paces itself to finish under the ceiling -- advisory, not a cut-off, and
the current form of the thinking budget (`budget_tokens` is a 400 on the
Claude 5 family). It is off by default, since no other provider has the knob
and a run with it is not one every provider can repeat; the value is written
into the results. The context window is 1M on both (gpt-6-astra
1.05M; the Claude 5 family's `max_input_tokens`); the context summarisation
works against the smaller of that window and 800k tokens (`COMPACT_TOKENS`;
180k before 2026-10-15), the same point on every provider, so runs compact
alike across them; the 32 MB request limit is bounded separately by the image
rule below, and `--context-tokens` overrides either way. Both adapters share
the clocks -- a 60 s idle limit on a stream (both carry reasoning progress while
the model thinks), a wall budget per call (`CALL_BUDGET_S` in harness/run.py:
300 s at `none`, 600 s at `low`, 1800 s from `medium` up) past which the round is discarded and the model told in one
sentence -- the retry rules (a 429 waits for the endpoint's own hint; a silent
stream is re-requested three times; a call that still fails for the
infrastructure's reasons is made again for the same round and does not use one
of the model's rounds -- three failed calls in a row, or ten in one episode, end
the case as an error that `--resume` re-runs), the image handling (every image kept, at
most 2000 px from its first request on, and sent in the same bytes on every later request,
so each request is the previous one plus the new turns) and prompt caching (OpenAI's automatic prefix cache,
Anthropic's top-level `cache_control`); every call's sizes and seconds are
in the record (`tokens.per_call`). Scoring runs in child processes from a separate pool, so a slow score
never holds an episode. Images go to OpenAI at `detail: high`. Every provider
speaks the same text-and-images protocol, so scores compare across vendors.

Runs of any size:

```sh
uv run python harness/run.py --model anthropic/claude-opus-5 --cases bank --effort high \
    --workers 6 --max-execs 3 --rep 0 --shard 0/2 --out results/opus5_high_r0_s0.json --resume
```

`--workers N` runs N episodes at once in threads (an episode waits on the API
or on its sandbox nearly all of the time). `--max-execs M` caps the sandbox
executions running at once in that process, whatever N is; each execution
may take 2 GB, so M is what the Docker host has to hold. `--rep k` is
the repetition index, recorded in every record and in the work-dir name so
reps of one case can run side by side. `--shard k/n` gives this process every
n-th case starting at k, so machines split one case list without a queue.
`--resume` re-reads `--out` and skips cases already scored there, re-running
only errors, so a run interrupted anywhere continues with the same command.
`tools/summarize.py` takes any number of result files.

Budget for the full contract: a part case is tens of thousands of input
tokens per round (cached after round one); an assembly case starts at 12–20
images per round. Reckon on a few dollars per part case and around ten per
assembly case at 40 rounds (2.1-beta); at 60 rounds reckon on more.

## What a record says about cost and time

Every record says when its episode ran, what it used and where its time went.
The leaderboard's cost, token and time columns are computed from these fields
([`docs/METRICS.md`](METRICS.md#cost-tokens-and-time)).

- `started_at`, `finished_at`: UTC. The start day picks the price the episode is
  costed at.
- `seconds`: the episode's wall time. `time` splits it:
  - `model`: the calls that answered.
  - `failed_calls`: attempts that failed.
  - `waits`: the harness's sleeps before asking again (429s and backoff).
  - `sandbox`, `sandbox_wait`: running the model's programs, and queueing for an execution slot.
  - `other`: staging and bookkeeping.

  Only `model` is the model's own time, and it depends on the network and the provider's load.
- `waits`: what the harness did between calls. `rate_limit_waits` and their
  seconds, `stalls` (silent streams asked again), `transient_retries`,
  `no_fence_retries` and `backoff_s`.
- `rounds_played`, `summaries`: the rounds the model played and the context summaries made.
- `tokens`:
  - Sums over the calls that reported usage: `input`, `cached`, `output` and
    `cache_write`. `reasoning` is the thinking inside `output`, where the
    provider reports it, over `reasoning_calls` of the `calls`.
  - `calls_failed`, `calls_usage_unknown`: calls that failed, or sent no usage.
    A call whose size is unknown makes the case's cost a lower bound.
  - `output_discarded`, `calls_discarded`: replies the harness threw away and
    asked again for. They are billed, but not counted in the token budget.
  - `truncated_replies`: replies cut off at the output ceiling.
  - `provider_cost_usd`: what OpenRouter or xAI said the calls cost.
  - `per_call`: each call's sizes, reasoning, seconds and state.
- `prior_attempts`: earlier attempts at the case that ended in an API or
  infrastructure error and were run again by `--resume`. Each one keeps its
  times, its tokens and its error. Their spend counts in the run's spend, not in the score.

## Check your setup before you spend anything

```sh
uv run python harness/run.py --model mock/oracle --cases examples --rounds 1
```

`mock/oracle` hands in the reference answer the way each prompt asks for it
(parts and an instances file on the assembly tasks, a solid or a graph on the
others) and must score 1.0 on every sample; `mock/dumb` hands in a box. Each
case's `expected.json` records those numbers and the commit they were measured
on. Two more checks:

```sh
uv run python tools/check_cases.py examples/task*/cases/* --deep    # the data is well formed
uv run python tools/verify_case.py examples/task1/cases/case1 your.step   # score one answer of yours
```

## Running your own agent

The harness is one file, `harness/run.py`: a provider turns the episode's
`(system, turns)` into a reply, nothing else is provider-specific. To plug in
another model or your own agent loop, add a provider there or drive
`envs.common.episode.run_episode` yourself with a `call_fn(system, turns) -> str`.
The interface a model sees — the prompt, the tools, the round protocol — is
`envs/common/episode.py` and `envs/common/sandbox.py`; the tools it can call are
`export`, `export_part`, `use_part`, `submit_assembly` and `crop`.

To run an existing agent CLI (Claude Code, Codex, Gemini CLI, mini-swe-agent, OpenHands) instead, with
no round cap and the 500k budget metered at the model API, use the **Customized harness** track:
[`own_agent/`](../own_agent/README.md). Its scores are reported apart from this one's.

To run an agent that has its own loop, tools and CAD kernel as a program of its own, declare it
as `[agents.<name>]` in `models.toml`, or in the git-ignored `models.local.toml`. It then runs
through `harness/agent_bridge.py`: the task goes in, one STEP and a usage record come back, and
`tools/bench.py` ranks it beside the models, marked ‡. Its code and transcripts never come into
this repository. See [`AGENTS.md`](AGENTS.md).

## Several models at once: models.toml and tools/bench.py

1. Put each key in `.env` at the repo root (`cp .env.example .env`). The file is git-ignored.
   A variable already exported in the shell takes precedence over the file. The test suite never reads `.env`.
2. Check what will run. A model whose key is missing is listed with the variable it needs:

   ```sh
   uv run tools/bench.py --check
   ```

3. Run the models, then read the leaderboard:

   ```sh
   uv run tools/bench.py                                    # every enabled model with a key, examples/task7
   uv run tools/bench.py --models sarvam-105b,glm-5.4       # these models only (by their names in models.toml)
   uv run tools/bench.py --cases examples/task7/cases/case06 --rounds 10    # a quick, cheap smoke run
   uv run tools/bench.py --models oracle,dumb               # the whole path with no key
   uv run tools/bench.py --per-tier 2                       # two cases of each group
   uv run tools/bench.py --difficulty hard,extreme --limit 4
   uv run tools/bench.py --difficulty extreme               # the extreme parts, in full and as briefs
   uv run tools/bench.py --detail brief                     # only the briefs
   ```

**Choosing the cases.** Every T7 case has a difficulty tier: easy, medium, hard or extreme
(the rubric is in [`tools/text2part/README.md`](../tools/text2part/README.md)). Some cases
are also **briefs**: the same part as a full case, but described the way an engineer briefs
a designer. A brief gives the function, the dimensions that matter, and the standards and
relations the rest follows from, so the model has to work the geometry out. Its case.json says
`detail: brief` and names the full case under `pair`. The two cases share one reference solid.
A tier's briefs form a group of their own (`extreme brief`).

Starting from `--cases`, the filters apply in this order:
- `--difficulty` keeps the named tiers, briefs included.
- `--detail full` or `--detail brief` keeps only the full cases or only the briefs.
- `--per-tier N` keeps the first N cases of each group.
- `--limit N` keeps N cases in all. It takes them from the groups in turn, easiest first,
  so even a small run covers every group.

The leaderboard gives a mean for each group next to the overall one. When a run has both
versions of a part, it adds **brief gap**: the mean, over those parts, of the full score minus
the brief score. A gap near 0 means the model does as well when it has to work the dimensions
out. A large gap means its score depends on being told every dimension. The gap is shown with
its count, e.g. `(3)`, when some pairs were not both scored.

**Results.** Each model runs as its own `harness/run.py` process. Its results file, log and
episode directories go to `results/bench/<time>/`. The ranking goes to `leaderboard.md`
(with a per-case table) and `leaderboard.json`. A run that stops part-way is finished
with `--out <that dir> --resume`. `--report <dir>` prints the leaderboard again.

Each row gives the score with its 95 % interval, then cost per case, cost per solved
case, model time per case and output tokens per case. A second table, *Cost, tokens and
time*, gives the run's spend and where the tokens and seconds went. `pareto_cost.svg` and
`pareto_time.svg` plot the score against cost and against model time, with the models no
other model beats on both axes joined into the frontier. Cost and score are never
combined into one number. The definitions are in
[`docs/METRICS.md`](METRICS.md#cost-tokens-and-time).

**Options.** `--jobs N` runs N models at once; their output then goes to the logs only.
`--workers N` runs N cases at once per model (default 2; each sandbox may take 2 GB).
`--reps N` runs every case N times; a case's reps are averaged before the cases are.

**Scoring rules** ([`tools/core_score.py`](../tools/core_score.py)).

- No submission scores 0.
- An API or infrastructure failure is pending. It counts neither as 0 nor in the mean, and the
  model's mean is starred as incomplete until a `--resume` run settles the case.
- `size ok` counts parts built at the specified size: volume within 5 % and every extent
  within 2 %. Size is not in the score, because `part_v1` normalises each shape to its own
  bounding box.
- Cost is list price, from the model's `price` in `models.toml` (in its own currency) or
  [`tools/prices.json`](../tools/prices.json). Each episode is costed at the price in
  effect on the day it started. The prices are frozen into `bench.json` when the run
  starts, so a report printed later gives the same costs.
  `--report <dir> --reprice` uses the current table instead.
- A price in another currency, such as Sarvam's in rupees, is converted to USD at the
  table's one dated rate (`_fx`). The run spend shows both.
- When no price covers the day, the cost is shown as unknown, never as 0. Sarvam's
  introductory price ends on 2026-12-31.
- `tools/check_prices.py` compares the table with two public price tables, pinned
  in `_crosscheck`. Run it by hand before changing the table.

**Adding a model or a provider.** A model is a `[[models]]` entry in
[`models.toml`](../models.toml):

```toml
[[models]]
name = "my-model"                 # leaderboard label and results file name
model = "openrouter/vendor/model" # <provider>/<model id>
images = false                    # it reads no images: only tasks that show none run
effort = "high"                   # optional; default: the provider's highest level
price = { input = 1.0, cached = 0.1, output = 4.0, currency = "USD" }   # optional, per 1M tokens
```

Leave `price` out when `tools/prices.json` lists the model.
- A price that changes on a date is a list, with each entry's days given as
  `from` and `until` (inclusive):
  `price = [{ input = 1, output = 4, until = "2026-12-31" }, { input = 2, output = 8, from = "2027-01-01" }]`.
- `cache_write` is the rate for prompt-cache writes, where the provider bills them apart.
- A model billed by a subscription plan instead of per token takes
  `price_as = "<provider>/<model id>"`. It is costed at that model's list price, and the
  leaderboard marks the cost as imputed (†).

Built-in providers need no declaration:

| Prefix | Notes |
|---|---|
| `anthropic/` | |
| `openai/` | |
| `gemini/` | |
| `xai/` | |
| `openrouter/` | any model OpenRouter serves |
| `opencode/` | |
| `mock/` | needs no key |

Any other OpenAI-compatible `/chat/completions` endpoint is a `[providers.<name>]` table,
with no code needed:

```toml
[providers.acme]
base_url = "https://api.acme.example/v1"
key_env = ["ACME_API_KEY"]
max_tokens = 32768                # the reply cap, thinking included, when --max-tokens is not given
context_tokens = 128000           # the window; the episode summarises its history before it fills

[providers.acme.effort]           # what each --effort level adds to the request
low = { reasoning_effort = "low" }
high = { reasoning_effort = "high" }
```

- Its models are `acme/<model id>`. The same prefix also works with `harness/run.py --model`.
- The other provider fields are listed at the top of `models.toml`. They include `token_param`
  (`max_tokens` or `max_completion_tokens`), `string_content`, `stream_usage`, `images`,
  `auth_header`, `extra_body` and `session_header` (a header sent with one id per episode,
  for an endpoint that keeps its prompt cache by session).
- A provider's options change only its own requests. The built-in providers are sent exactly
  what they were before.
- Streamed `reasoning_content` (Sarvam, Z.ai, DeepSeek) counts as thinking: it is logged,
  never taken as the reply.

**Sarvam and Z.ai, as declared in `models.toml`.**

- **Sarvam** (`sarvam/sarvam-105b`, `SARVAM_API_KEY`):
  - Endpoint and content: `/v2` endpoint, string content only, and `reasoning_effort` set to low, medium, high or max.
  - Images: none, so it runs T7 only.
  - Reply cap: limited by plan (4,096 / 16,384 / 128,000 tokens). `max_tokens` is set to 16,384; lower it if your plan allows less.
  - Prompt caching: `session_header = "x-session-affinity"` sends one id for all the requests of an episode.
    That lets the endpoint route them to where the prompt is already cached. The header is not yet checked
    against the live API.
  - Price: in rupees, in `tools/prices.json`, at the introductory rate through 2026-12-31.
- **Z.ai** (`zai/glm-5.4`, `ZAI_API_KEY`):
  - Effort: `reasoning_effort` set to low, high or max.
  - Usage: `stream_options` is not sent; the usage arrives on the last frame.
  - GLM Coding Plan keys: they work only on their own endpoint, `zai-coding/` (`ZAI_CODING_API_KEY`).

## Gemini

`--model gemini/<model-id> --effort low|medium|high`; the level is sent as `thinking_level`
(default high), and a model that rejects a level (a 400) is stepped down one level
(high -> medium -> low -> none sent); every record carries the level actually sent
(`effort_sent`). Output tokens include thinking. Authentication: `GEMINI_API_KEY` (or
`GOOGLE_API_KEY`); Vertex AI with `GOOGLE_GENAI_USE_VERTEXAI=true` and an express-mode key
in `GOOGLE_API_KEY`, or Application Default Credentials with `GOOGLE_CLOUD_PROJECT`
(`GOOGLE_CLOUD_LOCATION`, default `global`). `GEMINI_BASE_URL` points either at another
endpoint. Records carry `auth`, the route taken, never the key.
The adapter was smoke-tested on `gemini-3.8-flash`; please check model-specific details
(levels, endpoint, auth) on your side, and report `effort_sent`, `auth`, the model id,
rounds and rep with the numbers.

## Anthropic

`--effort low|medium|high|xhigh|max` is sent as `output_config.effort`, with
`thinking: {"type": "adaptive"}`; `max_tokens` is the model's own output ceiling, as the
Models API reports it. Use `ANTHROPIC_API_KEY`; an organization-level key, one not scoped
to a workspace, also needs `ANTHROPIC_WORKSPACE_ID` (sent as the `anthropic-workspace-id`
header). The default ladder is `low,medium,high,xhigh,max`. There is no step-down on a
400: a level the model refuses fails the call. If the Models API lists the model's levels
and the one asked for is not among them, the highest listed level below it is sent
instead, and the log says so.

Each assistant turn goes back as the API returned it, its `thinking` blocks and signatures
included. Requests carry the `thinking-binding-controls-2026-08-01` beta with
`thinking.block_binding.prefix_mismatch_behavior: "drop_block"`: a block whose conversation
changed is dropped by the API, not refused. The conversation only changes as a last resort
(past 600 images or 20 MB the oldest observation images leave in one chunk, down to 500
images or 14 MB, so each crossing is one edit; or a retry without images; both counted in
each record's `prefix_edits`), and each record counts what the API dropped
(`tokens.thinking_dropped`, with its `input_transformations`).

## OpenAI

`--effort low|medium|high|xhigh|max` is sent as `reasoning.effort` on the Responses API
(streamed, `reasoning.summary` `auto`, `max_output_tokens` 128k). Use `OPENAI_API_KEY`.
The default ladder is `low,medium,high,xhigh,max`. A 400 that names the effort steps it
down, `max` -> `xhigh` -> `high` -> not sent, and repeats the call; the lower level is kept
for the rest of that episode. The level actually sent is each record's `effort_sent`.
Requests are stateless (`store: false`) and ask for `include: ["reasoning.encrypted_content"]`;
each assistant turn goes back as the response's own output items, the reasoning item with its
encrypted content included.

## Core

Core, the 100 cases behind the published scores, is available under an agreement:
[benchcad.com/access.html](https://benchcad.com/access.html) (request access on
[Hugging Face](https://huggingface.co/datasets/BenchCAD/benchcad-2.0-core)).
These nine cases are development samples for aligning first.
