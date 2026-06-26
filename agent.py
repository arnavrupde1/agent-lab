"""
A minimal tool-using agent on the raw Anthropic Messages API.

This is the whole agent in one file. The only "agent" part is the while-loop
in run_agent(): the model decides to call a tool, we run it, feed the result
back, and repeat until it stops asking for tools. The model never executes a
tool itself -- it emits a structured request, and this program runs the tool
locally and returns the result.

Configuration comes from the environment (optionally a local .env file):
    ANTHROPIC_API_KEY   required -- your API key
    ANTHROPIC_BASE_URL  optional -- set to route through an Anthropic-compatible
                        gateway/proxy; leave unset to use the Anthropic API
    AGENT_MODEL         optional -- model id (default: claude-opus-4-8)

Run:
    pip install anthropic
    cp .env.example .env        # then fill in your values
    python agent.py
"""

import ast
import json
import operator
import os
import shlex
import subprocess
from pathlib import Path

import anthropic


# ---------------------------------------------------------------------------
# Configuration. Everything environment-specific (keys, endpoints) is read from
# the environment, optionally seeded from a local .env file -- nothing is
# hard-coded here, so the source is safe to publish.
# ---------------------------------------------------------------------------
def _load_dotenv(path: Path) -> None:
    """Seed os.environ from a simple KEY=VALUE .env file (no dependency)."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # A real environment variable always wins over the .env file.
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _resolve_api_key() -> str:
    """Return the API key from the environment.

    Falls back to a Claude Code apiKeyHelper (~/.claude/settings.json) when one
    is configured, so Claude Code users don't have to duplicate their key. The
    value never leaves this process.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]

    settings = Path.home() / ".claude" / "settings.json"
    if settings.is_file():
        helper = json.loads(settings.read_text()).get("apiKeyHelper")
        if helper:
            # Array-based exec (no shell) -- handles the common "echo '<key>'".
            out = subprocess.run(
                shlex.split(helper), capture_output=True, text=True, check=True
            )
            if out.stdout.strip():
                return out.stdout.strip()

    raise SystemExit(
        "Set ANTHROPIC_API_KEY (copy .env.example to .env and fill it in)."
    )


_load_dotenv(Path(__file__).with_name(".env"))

MODEL = os.environ.get("AGENT_MODEL", "claude-opus-4-8")
SYSTEM = (
    "You are a small assistant with a few tools. Use them when they help, "
    "and answer directly when they don't."
)

# base_url is optional: set ANTHROPIC_BASE_URL to route through a gateway/proxy;
# leave it unset to call the Anthropic API directly.
_client_kwargs = {"api_key": _resolve_api_key()}
if os.environ.get("ANTHROPIC_BASE_URL"):
    _client_kwargs["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
client = anthropic.Anthropic(**_client_kwargs)


# ---------------------------------------------------------------------------
# Tools: each is a plain Python function. We expose them to the model with a
# JSON-Schema description, and dispatch on the tool name when it calls one.
# ---------------------------------------------------------------------------

# A safe arithmetic evaluator. We deliberately do NOT use eval() -- that would
# run arbitrary code from model output. Instead we walk the AST and only allow
# numbers and basic math operators.
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '3 * (4 + 2)'."""
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


_WEATHER = {
    "san francisco": "62F, foggy",
    "new york": "75F, sunny",
    "london": "55F, rainy",
}


def get_weather(city: str) -> str:
    """Mock weather lookup (canned data, no real API)."""
    return _WEATHER.get(city.strip().lower(), f"No weather data for {city}.")


# The schemas the model sees. Descriptions matter -- they're how the model
# decides when to call each tool.
TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression. Use for any math.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression, e.g. '3 * (4 + 2)'",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'London'"}
            },
            "required": ["city"],
        },
    },
]

# name -> python function
DISPATCH = {"calculator": calculator, "get_weather": get_weather}


# ---------------------------------------------------------------------------
# The agent loop. `messages` IS the state -- we return it so a caller could
# keep the conversation going (we'll build on that in the next iteration).
# ---------------------------------------------------------------------------
def run_agent(user_input: str, messages: list | None = None):
    messages = messages or []
    messages.append({"role": "user", "content": user_input})

    while True:
        # We send only the core Messages-API fields. Newer params like
        # thinking={"type":"adaptive"} / output_config={"effort":...} aren't
        # always forwarded by gateways/proxies, so we keep the request portable.
        # Add them back if your endpoint supports them.
        resp = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        # Always append the full content (preserves tool_use blocks for the
        # next request -- the API is stateless, so this list is the memory).
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            return "[model refused this request]", messages

        if resp.stop_reason != "tool_use":
            # end_turn: the model answered. Pull out the text blocks.
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, messages

        # The model wants one or more tools. Run them all, then send every
        # result back in a SINGLE user message (required for parallel calls).
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            print(f"  -> tool call: {block.name}({json.dumps(block.input)})")
            try:
                output = DISPATCH[block.name](**block.input)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output}
                )
            except Exception as exc:  # return errors to the model, don't crash
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {exc}",
                        "is_error": True,
                    }
                )
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    for prompt in [
        "What's 17 * 23 plus 100?",
        "What's the weather in London, and is it warmer than San Francisco?",
    ]:
        print(f"\nUSER: {prompt}")
        answer, _ = run_agent(prompt)
        print(f"AGENT: {answer}")
