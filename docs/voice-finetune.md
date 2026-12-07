# Fine-tune a local model to write like you

This guide trains a small local model on your own writing so it can take an AI
draft and rewrite it the way you would. The result is an Ollama model called
`k-voice` that the deslopifier can call like any other model.

Why bother: in the step 4 tests, every rewrite by an off-the-shelf instruct model
scored ~100% AI on ZeroGPT, and when `dyna-supreme` merely reworded real human emails
4 of 5 jumped from 0% to 71–100%. The detector is reacting to the instruct models'
own wording. A model trained on your messages should write with your word choices
instead. Whether that's enough to pass is what step 8 measures.

**Time:** about an hour of setup, an evening of collecting and cleaning your writing,
1 to 2 hours of the local model writing drafts, under an hour of training, and
another hour to export, import and test.

## The plan in one table

| Step | What | Where |
| --- | --- | --- |
| 1 | Check the server | GPU server (192.168.1.200) |
| 2 | Install prerequisites | GPU server |
| 3 | Collect your writing | Your PC |
| 4 | Turn it into training pairs | Your PC (calls Ollama on the server) |
| 5 | Train (QLoRA with Unsloth) | GPU server, Ollama stopped |
| 6 | Merge and convert to GGUF | GPU server (or your PC if RAM runs out) |
| 7 | Import into Ollama | GPU server |
| 8 | Evaluate on ZeroGPT | Your PC |

The helper scripts live in [`finetune/`](../finetune):

| Script | Does |
| --- | --- |
| `collect.py` | Pulls your messages out of `.txt`, `.eml`, `.mbox`, `.jsonl`, `.csv` exports and cleans them. |
| `make_pairs.py` | Has a local model write an "AI version" of each message, giving (AI draft → your words) pairs. |
| `train.py` | Unsloth QLoRA training, saves the adapter, merges to 16-bit. |
| `merge_cpu.py` | Fallback merge on any machine with ~20 GB RAM, no GPU. |
| `Modelfile` | Ollama recipe with the exact prompt format the model was trained on. |
| `eval_voice.py` | Scores your real text, the AI draft and the rewrite on ZeroGPT. |
| `voice_prompt.py` | The one system prompt every script shares. |

`finetune/data/` and `finetune/out/` are gitignored, so your messages and model files
never get committed.

### Assumptions

Nobody has looked at the server's OS or driver setup yet, so this guide assumes:

- **Ubuntu 24.04 LTS** (22.04 works the same way). On another distro, swap the `apt`
  commands for yours.
- **The NVIDIA driver is already installed**, since Ollama is using all four GPUs.
  Step 2.1 checks this and covers installing it if not.
- **Ollama runs as the standard systemd service** from the official install script.
  If it runs in Docker, use `docker stop ollama` / `docker start ollama` instead of
  the `systemctl` lines.
- You have `sudo` on the server and can SSH into it from your PC.
- Versions checked on 7 December 2026: Unsloth 2026.12.3 (Python 3.9 to 3.14),
  PyTorch wheels with CUDA 12.8/13.0, TRL with `max_length` (the scripts also handle
  older versions).

---

## Step 1: check the server

SSH in from your PC (PowerShell has `ssh` built in):

```sh
ssh you@192.168.1.200
```

Then run these and note the answers:

```sh
cat /etc/os-release | head -2        # which Linux
nvidia-smi                           # driver version, "CUDA Version", 4 GPUs listed?
free -h                              # RAM and current swap
df -h ~                              # free disk in your home folder
systemctl status ollama --no-pager   # is Ollama a systemd service?
python3 --version
```

What you need:

- `nvidia-smi` lists four RTX 3060s and shows **CUDA Version 12.8 or higher** in the
  top right (that means driver 570 or newer). Lower is fine to start with; step 2.1
  says what to do.
- **At least 80 GB free disk**: the 4-bit base model (~6 GB), the 16-bit base for the
  merge (~16 GB), the merged model (~16 GB), the GGUF (~8.5 GB), swap (32 GB) and
  caches. You can delete most of it at the end.

## Step 2: install the prerequisites (server)

### 2.1 NVIDIA driver

If `nvidia-smi` worked and shows CUDA 12.8+, skip this.

If it shows an older CUDA version, or the command is missing:

```sh
sudo apt update
sudo ubuntu-drivers list             # shows the drivers Ubuntu offers
sudo apt install -y nvidia-driver-580
sudo reboot
```

After the reboot, `nvidia-smi` should list all four cards. Ollama will pick up the
new driver when it starts again.

You do **not** need to install the CUDA toolkit. The PyTorch wheels bring their own
CUDA runtime, and llama.cpp is only used for conversion here, which runs on the CPU.

### 2.2 System packages

Triton (used by Unsloth) compiles small GPU kernels on first run and needs a C
compiler and the Python headers:

```sh
sudo apt install -y build-essential python3-dev git git-lfs curl tmux cmake
```

### 2.3 Swap

The server has 14 GB of RAM. Training fits, but merging the adapter into the 16-bit
model briefly needs more, and Linux kills the process without swap. Add a 32 GB swap
file:

```sh
sudo fallocate -l 32G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab   # keep it after reboots
free -h                                                       # Swap: 32Gi
```

If `free -h` already showed a big swap, skip this. To remove it later:
`sudo swapoff /swapfile && sudo rm /swapfile` and delete the line from `/etc/fstab`.

### 2.4 Python environment with Unsloth

Use [uv](https://docs.astral.sh/uv/), which installs its own Python and picks the
right PyTorch build for your driver:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc                      # or open a new shell so `uv` is on PATH

uv venv ~/voice-env --python 3.12
source ~/voice-env/bin/activate
uv pip install unsloth --torch-backend=auto
```

Check it:

```sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# e.g. 2.9.1+cu128 True 4
python -c "import unsloth; print(unsloth.__version__)"
```

If `cuda.is_available()` is `False`, the driver is too old for the wheel uv picked;
go back to 2.1.

The base models used here are Unsloth's mirrors, which are not gated, so you don't
need a Hugging Face account. If downloads are slow, a free account and
`hf auth login` lifts the anonymous rate limit.

### 2.5 llama.cpp (for GGUF conversion)

Ollama runs GGUF files. llama.cpp's converter turns the trained model into one. Give
it its own venv so its packages can't clash with Unsloth's:

```sh
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
uv venv ~/gguf-env --python 3.12
VIRTUAL_ENV=~/gguf-env uv pip install -r ~/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

That's enough for an 8-bit (Q8_0) GGUF, which is what this guide uses. Only if you
also want a smaller 4-bit file, build the quantizer (CPU only, a few minutes):

```sh
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build ~/llama.cpp/build --config Release -j --target llama-quantize
```

### 2.6 Get the repo onto the server

The repo is private. Either clone it with a GitHub
[personal access token](https://github.com/settings/tokens) as the password
(the repo uses SHA-256 objects, which needs git 2.29 or newer; Ubuntu 24.04 has 2.43):

```sh
git clone https://github.com/KJRaven/AI-Deslopifier ~/AI-Deslopifier
```

or copy just the `finetune` folder from your PC (PowerShell):

```powershell
ssh you@192.168.1.200 "mkdir -p ~/AI-Deslopifier"
scp -r "C:\Users\Kai M\Documents\Projects\AI-Deslopifier\finetune" you@192.168.1.200:~/AI-Deslopifier/
```

---

## Step 3: collect your writing (PC)

This matters more than any setting. The model will only ever sound as much like you
as the examples do.

**What to gather:** writing of the kind you want the deslopifier to produce, mostly
emails and posts. Aim for **20,000 words at the very least; 50,000+ is better**. Only
text you wrote yourself, never the replies you were answering.

**Where to get it:**

- **Gmail:** [Google Takeout](https://takeout.google.com) → Mail → choose only the
  "Sent" label → you get an `.mbox` file.
- **Outlook:** dragging emails out of Outlook gives `.msg` files, which `collect.py`
  can't read. Open the mailbox in Thunderbird and export the Sent folder as
  `.eml`/`.mbox` instead, or copy the emails into `.txt` files.
- **Reddit, Discord, forums:** their data exports give `.csv`/`.json` files; point
  `--field` at the column with your message text.
- **Texts and chats:** short messages teach tone but not how you write longer
  emails. Paste your own messages into `.txt` files, several per file separated by a
  line containing only `---`.
- **Documents and posts you wrote:** save as `.txt`, one per file.

**Privacy:** a fine-tuned model can repeat things it saw in training. Before training,
search the data for anything you don't want the model to reproduce in an email to a
stranger: addresses, phone numbers, account numbers, passwords, other people's
private details. Delete or replace them. Everything stays on your machines; the
data and output folders are gitignored.

Put the exports in one folder, then from the repo root on your PC:

```powershell
python finetune/collect.py "C:\path\to\my-writing" --from you@gmail.com --signature "Cheers,"
```

- `--from` keeps only emails sent from that address (repeat for more addresses).
- `--signature` cuts your sign-off and everything after it (repeat for each variant).
  Quoted replies, `On ... wrote:` blocks, forwarded headers and "Sent from my
  iPhone" are removed automatically.
- Messages under 15 words or over 1,200 are skipped (`--min-words`, `--max-words`).

It prints the message and word count and writes `finetune/data/messages.jsonl`. Open
that file and skim it. Delete lines that aren't you (auto-replies, forwarded text,
templates you didn't write). Ten minutes here is worth more than any setting in step 5.

## Step 4: make training pairs (PC)

The model needs to learn "AI draft in, your wording out", because that is the job it
will do. So for every message you wrote, a local model writes the AI-assistant
version of it, and that becomes the input:

```powershell
python finetune/make_pairs.py --model dyna-supreme --host http://192.168.1.200:11434
```

This only sends chat requests to the model already loaded on the server; it doesn't
change anything there. It takes roughly 5 to 15 seconds a message, so 500 messages is
about 1 to 2 hours. It's safe to stop and rerun; finished drafts are cached.

It writes `finetune/data/train.jsonl` and `test.jsonl`. 10% of your messages are held
back for testing and never trained on. Open a few lines of `train.jsonl` and check the
drafts keep the same facts as your originals.

**Options:**

- `--mode notes` gives terse bullet notes as input instead of a polished draft.
  `--mode both` writes one of each per message. Earlier tests suggested ZeroGPT reacts
  to the AI draft's structure, not just its words, and "notes → your message"
  teaches the model to build the message from scratch in your shape. Start with the
  default; try `both` on a second run (step 8 explains when).
- Any model on the server works with `--model`; use one that is already loaded so
  nothing has to swap.

Copy the data to the server (PowerShell):

```powershell
scp -r "C:\Users\Kai M\Documents\Projects\AI-Deslopifier\finetune\data" you@192.168.1.200:~/AI-Deslopifier/finetune/
```

## Step 5: train (server)

### 5.1 Free the GPUs and RAM

Ollama keeps models loaded across all four cards and uses system RAM. Stop it for
the duration of training and export:

```sh
ollama ps                       # what's loaded (just to know)
sudo systemctl stop ollama
nvidia-smi                      # no processes, memory near 0 on all cards
free -h                         # most of the 14 GB free
```

Anything else that uses Ollama (including the deslopifier) will get connection errors
until you start it again in step 7.

### 5.2 Run the training

Use `tmux` so training survives a dropped SSH connection:

```sh
tmux new -s voice
source ~/voice-env/bin/activate
cd ~/AI-Deslopifier
python finetune/train.py
```

(Detach with `Ctrl+B` then `D`; reattach with `tmux attach -t voice`.)

What happens:

1. Downloads `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (~6 GB, once). Loading
   the pre-quantized 4-bit checkpoint keeps RAM use low; a 16-bit model would need
   16 GB just to load.
2. Trains a LoRA adapter (rank 16, all attention and MLP layers, 3 epochs, learning
   rate 2e-4, effective batch 8, sequences up to 2,048 tokens). Loss is computed only
   on your wording, not on the drafts.
3. Saves the adapter to `finetune/out/lora/`.
4. Prints one held-out draft, the model's rewrite and what you actually wrote, so
   you can judge the voice straight away.
5. Merges the adapter into a full 16-bit model in `finetune/out/merged/` (downloads
   the 16-bit base, ~16 GB, and uses swap).

It trains on **one** RTX 3060 (`--gpu 0` by default). An 8B model in 4-bit with LoRA
uses about 7 to 10 GB of its 12 GB. Splitting across cards would only make it slower.
With 300 to 600 pairs expect roughly 10 to 40 minutes.

**Reading the log:** `loss` should fall from somewhere around 2–3 to around 1–1.5.
`eval_loss` is printed after each epoch. If `eval_loss` goes up while `loss` keeps
dropping, the model is memorising your messages: rerun with `--epochs 2`. If both are
still falling at the end, try `--epochs 4`.

**Useful options:** `--epochs`, `--rank 32` (more capacity, for 50k+ words), `--lr`,
`--max-len 1024` (if you run out of VRAM), `--no-merge` (stop after the adapter),
`--merge-only` (just do the merge, from a saved adapter), `--base` (another Llama 3.x
instruct checkpoint). Other model families (Qwen, Gemma) need a different prompt
format in `train.py` and the `Modelfile`.

**If the merge gets killed** (`Killed` with no Python error), RAM ran out. The adapter
is already saved. Either add more swap and run `python finetune/train.py --merge-only`,
or do the merge on your PC: copy `finetune/out/lora` over, then

```powershell
pip install torch transformers peft accelerate safetensors
python finetune/merge_cpu.py --adapter finetune/out/lora --out finetune/out/merged
```

That needs about 20 GB of free RAM (Windows will also use its page file) and 32 GB
disk, and takes 10 to 20 minutes on CPU. Then do step 6 on the PC too: install Python
and run the same `git clone` / `pip install -r` lines from step 2.5 there.

## Step 6: convert to GGUF (server)

```sh
~/gguf-env/bin/python ~/llama.cpp/convert_hf_to_gguf.py finetune/out/merged \
    --outfile finetune/out/k-voice-q8_0.gguf --outtype q8_0
```

You get an ~8.5 GB file. Q8_0 is close to the original quality and fits on one
3060, so it's the one to use. If you built `llama-quantize` and want a ~4.9 GB file
instead (a little lower quality, faster):

```sh
~/gguf-env/bin/python ~/llama.cpp/convert_hf_to_gguf.py finetune/out/merged \
    --outfile finetune/out/k-voice-f16.gguf --outtype f16
~/llama.cpp/build/bin/llama-quantize finetune/out/k-voice-f16.gguf finetune/out/k-voice-q4_k_m.gguf Q4_K_M
```

(and change the `FROM` line in the Modelfile to match).

Once the GGUF exists you can free ~16 GB: `rm -rf finetune/out/merged`. Keep
`finetune/out/lora`; it's small and lets you re-export later.

## Step 7: import into Ollama (server)

```sh
sudo systemctl start ollama
cp finetune/Modelfile finetune/out/
cd finetune/out
ollama create k-voice -f Modelfile
ollama run k-voice "Hi team, I hope this message finds you well. I wanted to reach out regarding our weekly meeting. Would it be possible to move it from Monday to Wednesday going forward? This would allow us more time to prepare. Please let me know your thoughts."
```

The Modelfile sets the exact prompt layout and system prompt used in training, so
callers only send the draft. If the reply runs on, repeats itself or starts with
`assistant`, the template doesn't match; check that `finetune/Modelfile` wasn't edited
and that `ollama show k-voice --modelfile` shows the template from the file.

You can also create it from your PC without copying the GGUF to the server first:
`$env:OLLAMA_HOST="http://192.168.1.200:11434"; ollama create k-voice -f Modelfile`
uploads the file. That needs the Ollama CLI installed on the PC.

The server can only hold one large model at a time, so Ollama may unload
`dyna-supreme` to load `k-voice` and the other way round. `dyna-supreme` reloads on its next
request; to warm it up straight away run `ollama run dyna-supreme ""`.

## Step 8: evaluate (PC)

From the repo root on your PC, with the usual detector setup from the main README
(`DESLOPIFY_BROWSER_PATH` set to Chrome):

```powershell
$env:OLLAMA_HOST="http://192.168.1.200:11434"
python finetune/eval_voice.py --model k-voice --limit 10
python finetune/eval_voice.py --model k-voice --drafts bench/out --only-drafts
```

The first run takes your held-out messages and scores three texts each on ZeroGPT:
**you** (your real message), **draft** (the AI version the model was given) and
**voice** (the model's rewrite of it). The second rewrites the step 4 AI benchmark
samples. Each check takes 10–20 seconds. Results go to `finetune/out/eval.json`.

Compare against what earlier tests found (pass = AI score under 20%):

| Text | Earlier result |
| --- | --- |
| Real human emails (Enron, 2000–01) | 15/15 pass, all 0% |
| `dyna-supreme` rewording those human emails | 4/5 jumped to 71–100% |
| Any instruct-model rewrite of an AI draft (5 models) | ~100%, 0/10 pass |
| Best non-LLM engine (rules/extract) | 1/10 pass (one blog post) |

How to read your numbers:

- **`you` fails a lot:** ZeroGPT flags your own writing. No rewrite can do better than
  the real thing, so the bar needs rethinking, not the model.
- **`you` passes, `voice` passes on most:** it works. Next step is a `voice` engine in
  the deslopifier that calls `k-voice` with the system prompt from
  `finetune/voice_prompt.py`.
- **`voice` passes on your held-out drafts but not on the benchmark samples:** the
  benchmark drafts are long, generic, and on topics you never wrote about. Try
  `make_pairs.py --mode both` and retrain, so the model learns to rebuild a message
  from notes, and/or feed it the `restructure` engine's notes instead of the full draft.
- **`voice` still scores ~100%:** the voice is too faint. In order: more and cleaner
  data, `--epochs 4`, `--rank 32`, higher temperature (`PARAMETER temperature 1.0` in
  the Modelfile, then `ollama create` again).

Also read the rewrites in `eval.json` for facts: the model was trained to keep every
name, number and request, but check it does before trusting it with real mail.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `CUDA out of memory` while training | Check Ollama is stopped (`nvidia-smi` shows no other processes). Then `--max-len 1024`, or `--batch 1 --grad-accum 8`. |
| `Killed` with no traceback | Out of RAM. Check swap is on (`free -h`). For the merge, see the end of step 5. |
| `torch.cuda.is_available()` is `False` | Driver older than the PyTorch build. Update it (step 2.1) and reboot. |
| Errors mentioning `gcc`, `Python.h` or Triton | `sudo apt install build-essential python3-dev` (step 2.2). |
| Unsloth import complains about versions | Recreate the venv: `rm -rf ~/voice-env`, then step 2.4 again. |
| `convert_hf_to_gguf.py` says unknown architecture or tokenizer | Update llama.cpp: `git -C ~/llama.cpp pull`, rerun the `pip install -r` line. |
| `ollama run k-voice` rambles, repeats or never stops | Template mismatch. Recreate from the repo's `Modelfile` unchanged. |
| Rewrites copy the draft almost word for word | Too little training signal: more data or `--epochs 4`. Check `train.jsonl` targets really are your own messages. |
| Rewrites invent details or mention people from your emails | Memorisation. Fewer epochs, and clean personal details out of the data (step 3). |
| Ollama didn't come back after training | `sudo systemctl start ollama`, then `ollama ps`. |

## Sources

- Unsloth install: <https://unsloth.ai/docs/get-started/install/pip-install>
- Unsloth versions: <https://pypi.org/project/unsloth/>
- Unsloth saving / GGUF: <https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf>
- TRL `SFTTrainer` (prompt-completion data, `max_length`, `completion_only_loss`):
  <https://huggingface.co/docs/trl/sft_trainer>
- Unsloth Llama 3.1 8B 4-bit checkpoint:
  <https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit>
- Ollama import and Modelfile: <https://docs.ollama.com/import>, <https://docs.ollama.com/modelfile>
- NVIDIA 580 driver on Ubuntu 24.04: <https://ubuntuhandbook.org/index.php/2025/09/ubuntu-added-nvidia-580-driver/>
