"""Providers and models a person adds without code: models.toml, and the API
keys in .env.

models.toml (repo root; BENCHCAD_MODELS or --models-file names another) has
three parts:

  [providers.<name>]   an OpenAI-compatible /chat/completions endpoint the
                       harness does not have built in. The model spec is then
                       <name>/<model id>, e.g. sarvam/sarvam-105b.
  [agents.<name>]      an outside agent: a program with its own loop, tools and
                       prompts, which harness/agent_bridge.py runs once per case
                       (docs/AGENTS.md). The model spec is then <name>/<model id>.
  [[models]]           the models tools/bench.py runs: a label, a spec, and
                       what to run it with.

models.local.toml (repo root, git-ignored), when there is one and the default
models file is in use, is laid over it: its providers and agents are added
(a name in both takes the local table), its [[models]] appended. It is where
an agent that lives on this machine only is declared, with its paths.

.env (repo root, git-ignored) holds KEY=value lines. A variable already set in
the environment wins over the file; the file never prints or records a value.

Nothing here talks to a provider: harness/run.py turns a provider entry into a
Provider (register_providers), tools/bench.py runs the models.
"""
from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = ROOT / "models.toml"
LOCAL_MODELS_FILE = ROOT / "models.local.toml"
MODELS_FILE_ENV = "BENCHCAD_MODELS"
ENV_FILE = ROOT / ".env"
# Set to 1, neither .env nor models.local.toml is read: the test suite sets it
# (tests/conftest.py), so a developer's real keys never reach a test that
# expects them to be missing, and their local agents never reach its tables.
NO_DOTENV = "BENCHCAD_NO_DOTENV"

# What a [providers.<name>] table may hold. Anything else is refused, so a
# misspelt option is an error and not a setting that silently does nothing.
PROVIDER_FIELDS = {
    "base_url",        # https://... the endpoint's /v1-style root (required)
    "key_env",         # the variable(s) holding the key, first set wins; [] = no key (a local server)
    "auth_header",     # also send the key in this header (e.g. api-subscription-key)
    "token_param",     # max_tokens (default) | max_completion_tokens: the name of the reply cap
    "max_tokens",      # the reply cap sent when --max-tokens is not given (thinking included)
    "context_tokens",  # the context window; the episode summarises its history before it fills
    "string_content",  # true (default): a turn with no image goes as a plain string, not a list of parts
    "stream_usage",    # true (default): ask for usage with stream_options.include_usage
    "images",          # false: the endpoint takes no images; a case that shows images is refused
    "extra_body",      # fields added to every request
    "effort",          # {level = {fields}}: the request fields each --effort level sends
    "session_header",  # a header sent with one id per episode, so the endpoint can keep its prompt cache
    "note",            # free text
}
TOKEN_PARAMS = ("max_tokens", "max_completion_tokens")
# What an [agents.<name>] table may hold (harness/agent_bridge.py, docs/AGENTS.md).
# command, cwd and private_dir may name environment variables as ${NAME}
# (.env included); they are read when the agent runs, never stored.
AGENT_FIELDS = {
    "command",      # the program and its first arguments; the bridge adds --task, --work, ... (required)
    "cwd",          # the directory it runs in (default: the repo root)
    "key_env",      # variables it needs set (its API keys): checked before a run, never recorded
    "private_dir",  # where the agent keeps its own files (transcripts, traces); default ~/.benchcad/agents/<name>
    "timeout_s",    # wall seconds one case may take before it is stopped (default 3600)
    "images",       # true: the agent reads images (default false: only tasks that show none run)
    "efforts",      # the effort levels it takes; the last is its default
    "bills",        # the provider whose list price its calls are priced at (tools/prices.json <bills>/<model id>)
    "label",        # how the leaderboard names it
    "note",         # free text
}
AGENT_TIMEOUT_S = 3600
MODEL_FIELDS = {"name", "model", "enabled", "effort", "images", "max_tokens", "context_tokens",
                "rounds", "price", "price_as", "args", "note"}
# A price, per 1M tokens: input (uncached), cached (cache reads), output,
# cache_write (the provider's cache-write rate, where it bills one), currency,
# and from / until (YYYY-MM-DD, inclusive, UTC) for a price that holds only
# for a while; source and read say where it came from and when.
PRICE_FIELDS = {"input", "cached", "output", "cache_write", "currency", "from", "until", "source", "read", "note"}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class RegistryError(SystemExit):
    """A models.toml the harness cannot use, with where and why."""


def models_file(path: str | Path | None = None) -> Path:
    """The file to read: the one given, else $BENCHCAD_MODELS, else models.toml."""
    return Path(path or os.environ.get(MODELS_FILE_ENV) or MODELS_FILE)


def load_env_file(path: str | Path | None = None, environ=None) -> list[str]:
    """Set each KEY=value of `path` (default .env) that the environment does
    not already hold; return the names set (never the values). A missing file
    sets nothing. Lines may start with `export `; # starts a comment line;
    matching quotes around a value are removed."""
    path = Path(path) if path else ENV_FILE
    environ = os.environ if environ is None else environ
    if environ.get(NO_DOTENV) == "1" or not path.is_file():
        return []
    loaded = []
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not ENV_NAME.fullmatch(key):
            raise RegistryError(f"{path}:{n}: expected KEY=value")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if value and not environ.get(key):
            environ[key] = value
            loaded.append(key)
    return loaded


def _fail(where: str, why: str):
    raise RegistryError(f"{where}: {why}")


def _int(where: str, v) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        _fail(where, f"give a whole number above 0, not {v!r}")
    return v


def _bool(where: str, v) -> bool:
    if not isinstance(v, bool):
        _fail(where, f"give true or false, not {v!r}")
    return v


def _provider(src: str, name: str, t) -> dict:
    where = f"{src} [providers.{name}]"
    if not isinstance(t, dict):
        _fail(where, "must be a table")
    if not NAME.fullmatch(name):
        _fail(where, "a provider name is lower-case letters, digits, - and _")
    unknown = sorted(set(t) - PROVIDER_FIELDS)
    if unknown:
        _fail(where, f"unknown field {', '.join(unknown)}; the fields are {', '.join(sorted(PROVIDER_FIELDS))}")
    url = t.get("base_url")
    if not isinstance(url, str) or not re.match(r"https?://\S+$", url):
        _fail(where, "base_url must be the endpoint's http(s) URL, e.g. https://api.example.com/v1")
    keys = t.get("key_env", [])
    keys = [keys] if isinstance(keys, str) else keys
    if not isinstance(keys, list) or not all(isinstance(k, str) and ENV_NAME.fullmatch(k) for k in keys):
        _fail(where, "key_env is a variable name, or a list of them")
    out = {"base_url": url.rstrip("/"), "key_env": tuple(keys)}
    if "auth_header" in t:
        if not isinstance(t["auth_header"], str) or not re.fullmatch(r"[A-Za-z0-9-]+", t["auth_header"]):
            _fail(where, "auth_header is a header name")
        out["auth_header"] = t["auth_header"]
    out["token_param"] = t.get("token_param", "max_tokens")
    if out["token_param"] not in TOKEN_PARAMS:
        _fail(where, f"token_param is one of {', '.join(TOKEN_PARAMS)}")
    for k in ("max_tokens", "context_tokens"):
        if k in t:
            out[k] = _int(f"{where} {k}", t[k])
    for k, default in (("string_content", True), ("stream_usage", True), ("images", True)):
        out[k] = _bool(f"{where} {k}", t.get(k, default))
    body = t.get("extra_body", {})
    if not isinstance(body, dict):
        _fail(where, "extra_body must be a table")
    out["extra_body"] = body
    effort = t.get("effort", {})
    if not isinstance(effort, dict) or not all(isinstance(v, dict) for v in effort.values()):
        _fail(where, "effort maps each level to a table of request fields, e.g. high = { reasoning_effort = \"high\" }")
    out["effort"] = effort
    if "session_header" in t:
        if not isinstance(t["session_header"], str) or not re.fullmatch(r"[A-Za-z0-9-]+", t["session_header"]):
            _fail(where, "session_header is a header name, e.g. x-session-affinity")
        out["session_header"] = t["session_header"]
    if "note" in t:
        out["note"] = str(t["note"])
    return out


def _agent(src: str, name: str, t) -> dict:
    where = f"{src} [agents.{name}]"
    if not isinstance(t, dict):
        _fail(where, "must be a table")
    if not NAME.fullmatch(name):
        _fail(where, "an agent name is lower-case letters, digits, - and _")
    unknown = sorted(set(t) - AGENT_FIELDS)
    if unknown:
        _fail(where, f"unknown field {', '.join(unknown)}; the fields are {', '.join(sorted(AGENT_FIELDS))}")
    cmd = t.get("command")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) and c for c in cmd):
        _fail(where, "command is a list of strings, e.g. [\"${MY_AGENT_PYTHON}\", \"bench_adapter.py\"]")
    keys = t.get("key_env", [])
    keys = [keys] if isinstance(keys, str) else keys
    if not isinstance(keys, list) or not all(isinstance(k, str) and ENV_NAME.fullmatch(k) for k in keys):
        _fail(where, "key_env is a variable name, or a list of them")
    out = {"command": list(cmd), "key_env": tuple(keys),
           "timeout_s": _int(f"{where} timeout_s", t.get("timeout_s", AGENT_TIMEOUT_S)),
           "images": _bool(f"{where} images", t.get("images", False))}
    for k in ("cwd", "private_dir", "label", "note", "bills"):
        if k in t:
            if not isinstance(t[k], str) or not t[k]:
                _fail(where, f"{k} is a string")
            out[k] = t[k]
    if "bills" in out and not NAME.fullmatch(out["bills"]):
        _fail(where, "bills is a provider name, e.g. \"anthropic\"")
    if "efforts" in t:
        e = t["efforts"]
        if not isinstance(e, list) or not e or not all(isinstance(x, str) and x for x in e):
            _fail(where, "efforts is a list of level names, lowest first, e.g. [\"low\", \"medium\", \"high\"]")
        out["efforts"] = tuple(e)
    return out


def price_entry(where: str, p) -> dict:
    """One price, checked: per 1M tokens, its currency (USD by default), and
    the days it holds when it holds for a while."""
    if not isinstance(p, dict) or set(p) - PRICE_FIELDS or not {"input", "output"} <= set(p):
        _fail(where, "price is { input = .., output = .., cached = .., cache_write = .., currency = \"USD\", "
                     "from = \"YYYY-MM-DD\", until = \"YYYY-MM-DD\" }, per 1M tokens")
    for k in ("input", "cached", "output", "cache_write"):
        if k in p and (not isinstance(p[k], (int, float)) or isinstance(p[k], bool) or p[k] < 0):
            _fail(where, f"price.{k} must be a number")
    for k in ("from", "until"):
        if k in p and (not isinstance(p[k], str) or not DATE.fullmatch(p[k])):
            _fail(where, f"price.{k} is a date, YYYY-MM-DD")
    out = {"input": float(p["input"]), "cached": float(p.get("cached", p["input"])),
           "output": float(p["output"]), "currency": str(p.get("currency", "USD"))}
    if "cache_write" in p:
        out["cache_write"] = float(p["cache_write"])
    out.update({k: str(p[k]) for k in ("from", "until", "source", "read", "note") if k in p})
    return out


def _model(src: str, i: int, t) -> dict:
    where = f"{src} [[models]] #{i + 1}"
    if not isinstance(t, dict):
        _fail(where, "must be a table")
    unknown = sorted(set(t) - MODEL_FIELDS)
    if unknown:
        _fail(where, f"unknown field {', '.join(unknown)}; the fields are {', '.join(sorted(MODEL_FIELDS))}")
    spec = t.get("model")
    if not isinstance(spec, str) or "/" not in spec.strip("/"):
        _fail(where, "model is <provider>/<model id>, e.g. sarvam/sarvam-105b")
    name = t.get("name", spec.split("/", 1)[1])
    if not isinstance(name, str) or not LABEL.fullmatch(name):
        _fail(where, f"name {name!r}: letters, digits, '.', '-' and '_' (it names the results file)")
    where = f"{src} [[models]] {name!r}"
    out = {"name": name, "model": spec, "enabled": _bool(f"{where} enabled", t.get("enabled", True))}
    if "effort" in t:
        if not isinstance(t["effort"], str):
            _fail(where, "effort is a level name, e.g. \"high\"")
        out["effort"] = t["effort"]
    if "images" in t:
        out["images"] = _bool(f"{where} images", t["images"])
    for k in ("max_tokens", "context_tokens", "rounds"):
        if k in t:
            out[k] = _int(f"{where} {k}", t[k])
    if "price" in t and "price_as" in t:
        _fail(where, "give price or price_as, not both")
    if "price" in t:
        # One price, or a list of them for a price that changes on a date.
        p = t["price"]
        out["price"] = ([price_entry(where, x) for x in p] if isinstance(p, list) and p
                        else price_entry(where, p))
    if "price_as" in t:
        # Billed some other way (a subscription plan): priced at this model's
        # list price, and shown as imputed.
        if not isinstance(t["price_as"], str) or "/" not in t["price_as"].strip("/"):
            _fail(where, "price_as is <provider>/<model id>, a model tools/prices.json prices")
        out["price_as"] = t["price_as"]
    args = t.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        _fail(where, "args is a list of extra harness/run.py arguments, e.g. [\"--token-budget\", \"200000\"]")
    out["args"] = args
    if "note" in t:
        out["note"] = str(t["note"])
    return out


def _read(p: Path) -> dict:
    """One models file's providers, agents and models, each checked."""
    try:
        data = tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise RegistryError(f"{p}: {e}") from None
    unknown = sorted(set(data) - {"providers", "agents", "models"})
    if unknown:
        _fail(str(p), f"unknown section {', '.join(unknown)}; the file has [providers.<name>], "
                      f"[agents.<name>] and [[models]]")
    provs = data.get("providers", {})
    if not isinstance(provs, dict):
        _fail(str(p), "providers must be tables, [providers.<name>]")
    agents = data.get("agents", {})
    if not isinstance(agents, dict):
        _fail(str(p), "agents must be tables, [agents.<name>]")
    models = data.get("models", [])
    if not isinstance(models, list):
        _fail(str(p), "models must be a list of tables, [[models]]")
    return {"providers": {n: _provider(str(p), n, t) for n, t in provs.items()},
            "agents": {n: _agent(str(p), n, t) for n, t in agents.items()},
            "models": [_model(str(p), i, t) for i, t in enumerate(models)]}


def load(path: str | Path | None = None) -> dict:
    """{"file", "local_file", "providers": {name: options}, "agents": {name:
    options}, "models": [entries]} from the models file, with
    models.local.toml laid over the default one; empty when there is none and
    none was asked for by name."""
    p = models_file(path)
    default = not path and not os.environ.get(MODELS_FILE_ENV)
    local = (LOCAL_MODELS_FILE if default and LOCAL_MODELS_FILE.is_file()
             and os.environ.get(NO_DOTENV) != "1" else None)
    if not p.is_file():
        if not default:
            raise RegistryError(f"{p}: no such models file")
        out = {"file": None, "providers": {}, "agents": {}, "models": []}
    else:
        out = {"file": p, **_read(p)}
    out["local_file"] = local
    if local:
        more = _read(local)
        out["providers"] = {**out["providers"], **more["providers"]}
        out["agents"] = {**out["agents"], **more["agents"]}
        out["models"] = out["models"] + more["models"]
    where = " + ".join(str(f) for f in (out["file"], local) if f) or "models.toml"
    both = sorted(set(out["providers"]) & set(out["agents"]))
    if both:
        _fail(where, f"{', '.join(both)}: a name is a provider or an agent, not both (it is the model spec's prefix)")
    seen: set[str] = set()
    for m in out["models"]:
        if m["name"] in seen:
            _fail(where, f"two models are named {m['name']!r}; names must differ (they name the results files)")
        seen.add(m["name"])
    return out


def agent_of(reg: dict, spec: str) -> tuple[str, dict, str] | None:
    """(agent name, its table, model id) when `spec` is <agent>/<model id> for
    an [agents.<name>] of `reg`, else None (a provider's model)."""
    name, sep, model = spec.partition("/")
    if sep and model and name in (reg.get("agents") or {}):
        return name, reg["agents"][name], model
    return None


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand(value: str, environ=None) -> tuple[str, list[str]]:
    """`value` with each ${NAME} replaced by the variable's value, and the
    names that are not set (left in place). ~ at the start is the home dir."""
    environ = os.environ if environ is None else environ
    missing: list[str] = []

    def sub(m):
        v = environ.get(m.group(1))
        if not v:
            missing.append(m.group(1))
            return m.group(0)
        return v
    out = _VAR.sub(sub, value)
    return (os.path.expanduser(out) if out.startswith("~") else out), missing


def merge(base: dict, more: dict) -> dict:
    """`base` with `more` laid over it, tables merged key by key."""
    out = dict(base)
    for k, v in more.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
