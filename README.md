# Deslopifier

A tool that AI agents (such as Claude Code) can call to rewrite AI-generated text so
it reads as human-written. It runs entirely on local models through
[Ollama](https://ollama.com).

**Status:** step 1 of 4 (skeleton). Right now the tool does one LLM rewrite pass per
round. Rules-based filters, a meaning check and the AI-detector loop (ZeroGPT, GPTZero)
come in later steps.

## Setup

1. Install Ollama and pull a model:

   ```sh
   ollama pull llama3.1:8b
   ```

2. Install the tool (Python 3.11+):

   ```sh
   pip install -e .
   ```

3. Add it to Claude Code as an MCP server:

   ```sh
   claude mcp add deslopifier -- deslopifier-mcp
   ```

   Claude Code then has a `deslopify` tool. Ask it to "deslopify this text" or tell it
   to run outgoing writing through the tool.

## Configuration

Set these as environment variables (for Claude Code, pass them with
`claude mcp add deslopifier -e DESLOPIFY_MODEL=qwen3:14b -- deslopifier-mcp`).

| Variable | Default | What it does |
| --- | --- | --- |
| `DESLOPIFY_MODEL` | `llama3.1:8b` | Ollama model used for rewrites. Bigger models rewrite better but need more RAM. |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama is running. |
| `DESLOPIFY_MAX_ROUNDS` | `3` | Upper limit on rounds an agent can request. |
| `DESLOPIFY_TIMEOUT_S` | `300` | Timeout for one model call, in seconds. |

## Development

```sh
pip install -e '.[dev]'
pytest
```

Tests use a fake model, so they don't need Ollama running.
