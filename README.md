# Deslopifier

A tool that AI agents (such as Claude Code) can call to rewrite AI-generated text so
it reads as human-written. It runs entirely on local models through
[Ollama](https://ollama.com).

**Status:** step 3 of 4. Filters and the AI-detector loop are in place; step 4 is
testing and tuning on real samples.

## How it works

These rewrite engines are picked with `DESLOPIFY_ENGINE`:

- **`rules`** (default): no language model at all. A rule-based paraphraser
  (`src/deslopifier/paraphrase/`) drops stock email and post sentences, swaps formal or
  AI-favoured phrases from a phrase table, restructures sentences (clause order, passive
  to active, splitting and merging), turns short bullet lists into prose, and adds
  contractions and casual openers. Sentences ZeroGPT flagged in the last round get the
  heaviest treatment. Works without Ollama; Ollama is only used, if reachable, for the
  embedding part of the meaning check.
- **`style`**: a local model rewrites the text using a few real human messages as
  style examples (folder in `DESLOPIFY_STYLE_EXAMPLES`), samples several candidates at
  high temperature with `min_p`, keeps the one it found least predictable (lowest
  mean token log-probability), then applies a light rule-based pass.
- **`extract`** and **`restructure`** say less on purpose. Every meaning-preserving
  rewrite kept the draft's point-by-point case, which is what ZeroGPT seems to flag, so
  these keep only the main point and the strongest specifics and fold them into one or
  two loose paragraphs (up to four for long posts). `extract` does it without a model,
  by keeping the sentences that carry the ask, numbers, dates and names, then runs the
  rule-based paraphraser. `restructure` has a local model write notes on the main point,
  then write a short fresh message from them in the style of real human examples,
  keeping the least predictable of several candidates. Their meaning check allows big
  length changes and some dropped facts. Use them only when a shorter text is fine.
- **`llm`**: the model-based chain described below.
- **`hybrid`**: a model rebuilds the text from notes, then the rule-based paraphraser runs.

In tests on ZeroGPT, model rewrites from five different local models all still scored
~100% AI, while rule-based changes were the only thing that moved the score, which is
why `rules` is the default.

### The `llm` engine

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

### Detector loop

After the input and after each round, the text is scored on the free **ZeroGPT** and
**GPTZero** web pages. Playwright opens a real browser on your computer, pastes the
text, presses scan and reads the score. The loop stops as soon as every detector's AI
score is below the threshold (20% by default), or after `DESLOPIFY_MAX_ROUNDS` rounds.
If no round passes, you get the round the detectors liked best. Text that already
passes is returned untouched.

Each check takes 10 to 20 seconds. Free limits: ZeroGPT takes up to 15,000 characters;
GPTZero needs at least 250 characters and gives guests a monthly allowance. As of
December 2026 GPTZero sometimes shows a captcha to automated browsers; the tool does
not solve it, so set `DESLOPIFY_DETECTORS=zerogpt` if it keeps appearing. If either
site changes its page, the selectors in `src/deslopifier/detectors/web.py` need updating.

The tool returns the text plus a per-pass report and a "burstiness" score (how much
sentence length varies) before and after.

## Setup

1. Install Ollama and pull a model:

   ```sh
   ollama pull llama3.1:8b
   ollama pull qwen3-embedding:4b
   ```

2. Install the tool (Python 3.11+) and the browser used for detector checks:

   ```sh
   pip install -e '.[web]'
   playwright install chromium
   ```

3. Add it to Claude Code as an MCP server:

   ```sh
   claude mcp add deslopifier -- deslopifier-mcp
   ```

   Claude Code then has a `deslopify` tool (and `check_ai_score`, which only scores). Ask it to "deslopify this text" or tell it
   to run outgoing writing through the tool.

## Fine-tuning a model on your own voice

[docs/voice-finetune.md](docs/voice-finetune.md) is a step-by-step guide (with helper
scripts in `finetune/`) to training a local model on your own writing, so it can rewrite
AI drafts the way you write, then importing it into Ollama and scoring it on ZeroGPT.

## Command line

```sh
deslopifier run essay.txt            # rewrite until the detectors pass
deslopifier run essay.txt --no-check # rewrite once, no detector checks
deslopifier check essay.txt          # just score it
```

## Configuration

Example for a shared Ollama server on the LAN, using a model that is already loaded
there so no slow reload is needed:

```sh
claude mcp add deslopifier \
  -e OLLAMA_HOST=http://192.168.1.200:11434 \
  -e DESLOPIFY_MODEL=dyna-supreme \
  -e DESLOPIFY_EMBED_MODEL=qwen3-embedding:4b \
  -- deslopifier-mcp
```

Set these as environment variables (for Claude Code, pass them with
`claude mcp add deslopifier -e DESLOPIFY_MODEL=qwen3:14b -- deslopifier-mcp`).

| Variable | Default | What it does |
| --- | --- | --- |
| `DESLOPIFY_ENGINE` | `rules` | `rules` (no LLM), `extract` (no LLM, shortens), `restructure` (shortens), `style`, `llm`, or `hybrid`. |
| `DESLOPIFY_INTENSITY` | `0.7` | How aggressively the rule-based paraphraser changes text (0 to 1). Flagged sentences always get 1. |
| `DESLOPIFY_STYLE_EXAMPLES` | `~/.deslopifier/style-examples` | Folder of real human-written `.txt` messages used as style examples by the `style` and `restructure` engines. |
| `DESLOPIFY_CANDIDATES` | `4` | Candidates the `style` and `restructure` engines sample per rewrite. |
| `DESLOPIFY_MODEL` | `llama3.1:8b` | Ollama model used for rewrites. Bigger models rewrite better but need more RAM. |
| `DESLOPIFY_EMBED_MODEL` | `qwen3-embedding:4b` | Ollama embedding model for the meaning check. Set to empty to skip the similarity part. |
| `DESLOPIFY_MIN_SIMILARITY` | `0.85` | How similar a rewrite must stay to the original (0 to 1). |
| `DESLOPIFY_THINK` | `false` | Ask thinking models (Qwen 3.x, DeepSeek R1) not to think, which is faster. `auto` leaves it to the model. |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama is running. |
| `DESLOPIFY_MAX_ROUNDS` | `5` | Most rounds before giving up and returning the best one. |
| `DESLOPIFY_DETECTORS` | `zerogpt,gptzero` | Which detector sites to check. Empty turns the loop off. |
| `DESLOPIFY_THRESHOLD` | `0.2` | Pass when every detector scores the text below this AI probability. |
| `DESLOPIFY_BROWSER_PATH` | unset | Path to an installed Chrome or Edge, if Playwright's own browser won't start (seen on some Windows PCs). |
| `DESLOPIFY_BROWSER_CHANNEL` | unset | Alternative to the path: `chrome` or `msedge` uses the installed browser. |
| `DESLOPIFY_HEADLESS` | off | Set to `1` to hide the browser window (sites may block this). |
| `DESLOPIFY_TIMEOUT_S` | `300` | Timeout for one model call, in seconds. |

## Development

```sh
pip install -e '.[dev]'
pytest
```

Tests use a fake model and local copies of the detector pages, so they need neither
Ollama nor internet access.
