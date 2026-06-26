# agent-lab

A from-scratch custom AI agent built on the raw Anthropic Messages API loop — a
minimal, readable example of how an agent actually works: a model, some tools,
and a loop.

## How it works

The model never runs your tools. It emits a structured "I want to call tool X"
request; this program runs the tool locally and feeds the result back, looping
until the model is done. The whole agent is one `while` loop in `agent.py`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env     # then edit .env with your key
```

Configuration (via environment variables or the `.env` file):

| Variable | Required | Purpose |
|----------|----------|---------|
| `ANTHROPIC_API_KEY` | yes | Your API key (or a gateway key). |
| `ANTHROPIC_BASE_URL` | no | Route through an Anthropic-compatible gateway/proxy. Unset = Anthropic API directly. |
| `AGENT_MODEL` | no | Model id (default `claude-opus-4-8`). |

`.env` is gitignored, so your key and any private endpoint stay local.

## Run

```bash
./run.sh                 # uses the venv, no activation needed
```

or

```bash
source .venv/bin/activate && python agent.py
```

## Layout

| File | Purpose |
|------|---------|
| `agent.py` | The agent: tool definitions + the Messages-API loop. |
| `requirements.txt` | Pinned dependencies. |
| `.env.example` | Template for local configuration (copy to `.env`). |
| `run.sh` | Run inside the venv without activating it. |

## License

[MIT](LICENSE)
