<div align="center">

# OriginShape CAD Benchmark

**How well do AI models and agents rebuild real parts as CAD, and what does each answer cost?**

[![Website](https://img.shields.io/badge/🌐%20Website-originshape.design-2ea44f.svg)](https://originshape.design)
[![Try Oscar](https://img.shields.io/badge/Try-Oscar-orange.svg)](https://app.originshape.design)
[![Oscar for FreeCAD](https://img.shields.io/badge/GitHub-Oscar%20for%20FreeCAD-black.svg)](https://github.com/Originshape/Oscar-Freecad)
[![Built on BenchCAD](https://img.shields.io/badge/Built%20on-BenchCAD%202.1-blue.svg)](https://github.com/BenchCAD-org/benchcad-2-main)

</div>

---

[OriginShape](https://originshape.design) builds **Oscar**, an AI copilot for reverse engineering.
Oscar reads a 3D scan and rebuilds the part as editable CAD:
- It runs [in the browser](https://app.originshape.design).
- It runs inside FreeCAD, through the open-source
  [Oscar for FreeCAD](https://github.com/Originshape/Oscar-Freecad) workbench, where it builds a
  native feature tree.
- It is built into OriginShape Studio, our complete reverse-engineering studio, which is in
  development.

This repository is how we measure that kind of work. We use it to answer three questions about
Oscar and about the AI models it can run on:
- Does the part come out right?
- How much does it cost?
- How long does it take?

The model or agent works in a sandbox and writes a program each round. The geometry it hands in
is executed and scored against a reference part. The scoring is deterministic, with no AI judge.

The harness, the sandbox, the scorers and the drawing-based tasks come from
[BenchCAD](https://github.com/BenchCAD-org/benchcad-2-main), which we forked. See
[Credits](#credits).

## What we measure

| Track | Input → output | Status |
|---|---|---|
| **T7: text → part** | A written specification in mm goes in and a CadQuery part comes out, scored with `part_v1`. No image is shown, so a text-only model such as Sarvam's `sarvam-105b` takes the same task as a vision model. Some cases are **briefs**: they give the function, the dimensions that matter and the standards to follow, so the model has to work out the design intent. | 25 open dev cases |
| **T8: scan → parametric CAD** | A 3D scan goes in, and a parametric model with its feature tree comes out. It will be scored on the geometry and on the feature tree, against how a human reverse engineer would model the part. It is where Oscar will be measured, on parts OriginShape supplies. | Planned |
| **T1 to T6** (BenchCAD Core) | Drawings, views, photos and parts go in, and parts, assemblies or a schematic come out. These are BenchCAD's tasks, kept as they are. | From BenchCAD, see [`docs/BENCHCAD_CORE.md`](docs/BENCHCAD_CORE.md) |

Every result comes with its cost and time, not just its score:
- **The score** carries its 95 % interval.
- **Cost** is given per case and per solved case, at list price.
- **The model's time** is given per case.
- **Tokens** are counted with each provider's own tokenizer.

Two charts plot score against cost and against time. Cost and score are never blended into one
number. The definitions are in [Cost, tokens and time](docs/METRICS.md#cost-tokens-and-time).

**Why we built it**
- **Scan-to-CAD has no benchmark to measure against.** We need one for Oscar, and T8 is that
  benchmark. T7 and the briefs are the step before it: they test whether a model can turn
  engineering intent into an exact part.
- **Choosing a model needs more than accuracy.** Oscar can run on several AI providers, and
  choosing between them needs accuracy, cost and speed together. So every row of the leaderboard
  shows all three.
- **Text-only models need a fair task.** BenchCAD's tasks show drawings, photos and renders,
  which a text-only model cannot read. T7 asks for the same kind of work in text alone.

## Run it

You need Docker, because the model's code runs in a sandbox, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Originshape/benchcad-benchmark && cd benchcad-benchmark
cp .env.example .env            # put in the keys you have; .env is git-ignored
uv run tools/bench.py --check   # which models would run, which keys are missing
uv run tools/bench.py --models sarvam-105b --cases examples/task7/cases/case06 --rounds 10   # a cheap first run
uv run tools/bench.py           # every enabled model with a key, on all 25 T7 cases
uv run tools/bench.py --models oracle,dumb   # the whole path, with no key and no API call
```

**Models.** The models are listed in [`models.toml`](models.toml), and their keys go in `.env`.
- Sarvam, Z.ai, OpenAI, Anthropic, Google, xAI and OpenRouter work out of the box.
- Any other OpenAI-compatible provider takes a few lines of TOML and no code.
- Each model runs as its own harness process, under the same episode and scoring rules.

**Results** go to `results/bench/<time>/`:
- **`leaderboard.md` and `leaderboard.json`** give:
  - the score and its 95 % interval;
  - the mean for each difficulty tier, and the brief gap;
  - cost per case and per solved case;
  - model time and output tokens per case.

  A second table shows the run's spend, the calls that failed or were retried, and where the time
  went.
- **`pareto_cost.svg` and `pareto_time.svg`** plot score against cost and against time. The models
  that no other model beats on both axes are joined into the frontier.

A run that stops part-way finishes with `--out <that dir> --resume`. The options are listed under
[Several models at once](docs/RUNNING.md#several-models-at-once-modelstoml-and-toolsbenchpy).

**The T7 cases.** [`examples/task7`](examples/task7/README.md) has twenty-five cases: five in each
difficulty tier (easy, medium, hard, extreme), and the five extreme parts again as briefs.
- The brief gap is the score on the full version of a part minus the score on its brief. It shows
  how much a model depends on being given every dimension.
- A case is admitted only if a rebuild from its text alone scores 0.99 or above against the
  reference.
- The cases are public, so a score on them is a development score.

**Reading cost and time.**
- *Cost* is list price, from [`tools/prices.json`](tools/prices.json) or `models.toml`.
  - Each episode is costed at the price in effect on the day it started, and the prices are frozen
    when the run starts.
  - A price in rupees, such as Sarvam's, is converted at one dated rate.
  - When no price covers the day, the cost is shown as unknown, never as 0.
- *Model time* depends on the network and on the provider's load, so it is indicative and never
  used to rank.
- *Tokens* are each provider's own count, so they are not comparable across tokenizers.

Before you change a price, run `uv run tools/check_prices.py`. It compares the table with two
public price lists.

## Our research

The [OriginShape blog](https://originshape.design/blog) has plain-language notes on reverse
engineering. Three are close to what this benchmark measures:
- [Scan to CAD, explained](https://originshape.design/blog/scan-to-cad-explained);
- [Design intent: why a worn part isn't the drawing](https://originshape.design/blog/design-intent-reverse-engineering);
- [Is your rebuilt CAD right? Check it before you cut metal](https://originshape.design/blog/check-reverse-engineered-cad).

## Credits

**BenchCAD.** This repository is a fork of [BenchCAD 2.1](https://github.com/BenchCAD-org/benchcad-2-main),
by the BenchCAD team ([benchcad.com](https://benchcad.com)). The following are their work, and the
credit for them is theirs:
- the episode harness and the sandbox;
- the `part_v1`, `asm_v1` and `ecad_v2` scorers;
- tasks T1 to T6;
- the Core dataset and its published lines.

Their instructions for running and reporting Core are in
[`docs/BENCHCAD_CORE.md`](docs/BENCHCAD_CORE.md).
- A Core score you report should be run from one of their release tags (`v2.1` is the current one).
- The Core dataset needs their [access approval](https://benchcad.com/access.html), and this
  repository does not redistribute it.
- For questions about T1 to T6, Core or their leaderboard, contact the BenchCAD team at
  benchcad.team@gmail.com.

**What we changed in their code.** Every record now carries timing and cost fields, and the price
table was corrected and extended. The T1 to T6 prompts, limits and scorers are unchanged. The cost
figures that `tools/core_score.py` prints can differ from upstream's.

**gNucleus.** T7's case01 to case12 come from gNucleus' [Parametric CAD Bench](https://huggingface.co/datasets/gnucleus-ai/cad-gen-freecad),
© gNucleus AI, Inc., under the Apache License 2.0. The licence and the changes we made are in
[`examples/task7`](examples/task7/README.md). case13 to case25 were written for this repository.

## More

- [`docs/RUNNING.md`](docs/RUNNING.md): providers, flags, clocks, `models.toml` and
  `tools/bench.py`, and running your own agent.
- [`docs/AGENTS.md`](docs/AGENTS.md): an outside agent (its own loop and tools) on these cases,
  through `harness/agent_bridge.py`.
- [`docs/METRICS.md`](docs/METRICS.md): every metric, and the cost, token and time figures.
- [`docs/CASE_FORMAT.md`](docs/CASE_FORMAT.md): a case and a submission.
- `envs/<task>/TASK.md`: the prompt each task gives the model.

OriginShape: [originshape.design](https://originshape.design) ·
[contact](https://originshape.design/contact) · [X](https://x.com/originshape) ·
[YouTube](https://www.youtube.com/@originshape) · [GitHub](https://github.com/Originshape)
