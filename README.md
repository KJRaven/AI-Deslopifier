# Deslopifier

A tool that AI agents (such as Claude Code) can call to rewrite AI-generated text so
it reads as human-written. It runs entirely on local models through
[Ollama](https://ollama.com).

**Status:** step 2 of 4. The filter chain is in place; the AI-detector loop (ZeroGPT,
GPTZero) comes in step 3.

## How it works

Each round runs the text through four filters:

1. **Rules**: strips well-known AI tells with no model involved: em dashes, stock
   phrases ("it's important to note", "delve into", "in today's fast-paced world"),
   stock openers ("Furthermore,", "In conclusion,"), markdown and curly quotes.
2. **Rewrite**: a local model rewrites the text in plain, casual prose.
3. **Rhythm**: a local model varies sentence length and structure. Detectors lean on
   how uniform sentences are. Skipped when the text is already varied.
4. **Rules** again, since models tend to put some tells back.

Every model rewrite goes through a **meaning check** against the original text: all
numbers must survive, most names must survive, the length can't swing more than 40%,
and an embedding model must rate it as similar. A rewrite that fails is retried once,
then dropped in favour of the last good version.

The tool returns the text plus a per-pass report and a "burstiness" score (how much
sentence length varies) before and after.

## Setup

1. Install Ollama and pull a model:

   ```sh
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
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
| `DESLOPIFY_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for the meaning check. Set to empty to skip the similarity part. |
| `DESLOPIFY_MIN_SIMILARITY` | `0.85` | How similar a rewrite must stay to the original (0 to 1). |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama is running. |
| `DESLOPIFY_MAX_ROUNDS` | `3` | Upper limit on rounds an agent can request. |
| `DESLOPIFY_TIMEOUT_S` | `300` | Timeout for one model call, in seconds. |

## Development

```sh
pip install -e '.[dev]'
pytest
```

Tests use a fake model, so they don't need Ollama running.
