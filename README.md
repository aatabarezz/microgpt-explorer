# μGPT Explorer

A visual web interface built on top of [Andrej Karpathy's microgpt](https://karpathy.ai/microgpt.html) — the beautiful 200-line pure Python implementation of a GPT from scratch.

**[→ Try it yourself](#quick-start)** · Built by [Altan Atabarut](https://github.com/aatabarezz)

---

## Screenshots

### ① Load — pick a dataset or paste your own
![Load tab](screenshots/screenshot-load.png)
Two preset datasets built in. Or paste any plain-text list of documents and the model will learn from it.

---

### ② Train — watch the pipeline animate live
![Train tab idle](screenshots/screenshot-train.png)
Before training starts every node is idle (grey). Hit Start and they light up one by one as each stage runs.

![Train tab running](screenshots/screenshot-train-live.png)
During training the active node pulses blue; completed nodes turn green. The header badge tracks the current stage in real time.

---

### ② Train — click any node for a live explanation

**Tokenizer node** — shows the actual document being processed this step, its character→ID mapping, and the full vocabulary table.
![Tokenizer detail](screenshots/screenshot-node-tokenizer.png)

**GPT Forward node** — shows token + position embedding vectors, the full 16→64→16 MLP node diagram with all weights, the attention Q/K/V equations, and the live top-5 predicted next tokens with probabilities.
![GPT Forward detail](screenshots/screenshot-node-forward.png)

---

### ③ Report — loss curve with overlays + mid-training samples
![Report tab](screenshots/screenshot-report-overlays.png)
The loss curve updates every 5 steps. Toggle the amber **Trendline** (linear regression) and green **Moving avg** overlays to see the signal through the noise. Every 100 steps the model generates 5 sample names so you can watch coherence improve over time.

---

### ④ Infer — generate and compare across training stages
![Infer tab](screenshots/screenshot-infer.png)
Each generation is stamped with its run ID, training step, loss at that moment, temperature, and timestamp. Useful for comparing how much better the outputs get as training progresses.

---

## Why I built this

I came across Karpathy's microgpt in early 2026 and it stopped me cold. 200 lines. No dependencies. A complete GPT — tokenizer, autograd engine, transformer architecture, Adam optimizer, training loop, inference — all of it, in a single file you can read in one sitting.

I've been trying to properly understand how LLMs work at the mechanical level for a while. Reading the code helped, but I wanted to *see* it. Watch the loss fall in real time. Click on the "Backward" node and understand what's actually happening there. Swap in my own dataset and see what the model hallucinates.

So I wrapped it in a small FastAPI backend and a single-page UI that lets you do exactly that.

---

## What it does

**① Load** — Pick a dataset or paste your own. Two presets built in:
- 🇺🇸 English names (32k, from Karpathy's makemore)
- 🇹🇷 Turkish neighbourhood names (16k, my own dataset)

**② Train** — Watch the training pipeline animate step by step: `Dataset → Tokenizer → GPT Forward → Loss → Backward → Adam`. Click any node to get a live explanation of what that step is doing *right now*, with the actual current document, token IDs, probabilities and gradients.

**③ Report** — Live loss curve with optional linear trendline and moving average overlay. Mid-training name samples appear every 100 steps so you can watch the model go from nonsense to something plausible.

**④ Infer** — Generate names at any temperature. Each run is saved with its step count, loss at that moment, and timestamp so you can compare quality across training stages.

---

## What microgpt actually is

*This section is my summary of Karpathy's [original blog post](https://karpathy.ai/microgpt.html) — go read the full thing, it's worth it.*

A language model is just a function: given a sequence of tokens, predict the probability distribution over what comes next. Do that autoregressively — feed each output back as the next input — and you get generation. That's it. That's ChatGPT too, just at a wildly different scale.

microgpt implements this from scratch in five parts:

**Autograd (`Value` class)** — Every number in the model is a `Value` object that tracks how it was computed. When you call `.backward()` on the loss, it walks the computation graph in reverse topological order and applies the chain rule at every node. Multiply two values? The local gradients are `b` and `a`. Add them? Both get `1`. That's literally all backprop is: `child.grad += local_grad × parent.grad`, repeated until you reach the parameters. The same algorithm PyTorch runs, just on scalars instead of tensors.

**Tokenizer** — Every unique character in the dataset gets an integer ID. A special `BOS` token wraps each document on both sides: `[BOS, e, m, m, a, BOS]`. The model learns that BOS means "start here" and "stop here". No tiktoken, no BPE — just a sorted list of characters.

**GPT architecture** — One transformer layer: token embedding + position embedding → RMSNorm → multi-head attention → residual → RMSNorm → MLP → residual → LM head. The attention block is the *only* place a token can look at tokens before it (communication). The MLP processes each position independently (computation). That alternation is the core of every transformer ever built.

**Training loop** — Pick a document, run the forward pass token by token building a KV cache, compute cross-entropy loss (`-log(p(correct token))`), call `.backward()`, update with Adam. Repeat. The loss starts at ~3.3 (random guessing among 27 tokens: -log(1/27)) and falls to ~2.3 over 1000 steps.

**Inference** — Start with BOS, sample the next token from the softmax distribution (scaled by temperature), feed it back in, repeat until another BOS appears. Lower temperature = more conservative. Higher = more creative (and more chaotic).

The gap between this and GPT-4 is engineering, not algorithm. Bigger matrices, more layers, better hardware, better data, post-training. The core loop is identical.

---

## Quick start

```bash
git clone https://github.com/aatabarezz/microgpt-explorer
cd microgpt-explorer
pip install -r requirements.txt
uvicorn server:app --port 7860 --reload
```

Open [http://localhost:7860](http://localhost:7860).

No GPU needed. Runs fine on a laptop. One training run (~1000 steps) takes 1–2 minutes in pure Python.

---

## Bring your own dataset

Any plain text file with one document per line works. Paste it directly in the Load tab, or host it anywhere and paste the raw URL. The model will learn whatever statistical patterns are in it — names, words, places, whatever. The vocabulary is built automatically from whatever characters appear.

My Turkish neighbourhood dataset: [aatabarezz/mahalle-dataset](https://github.com/aatabarezz/mahalle-dataset)

---

## Stack

- **Backend**: Python + FastAPI + Server-Sent Events for live streaming
- **Frontend**: Vanilla JS + Chart.js — no framework, no build step
- **Core ML**: Karpathy's microgpt algorithm, embedded verbatim in `server.py`

---

## Credits

All the hard thinking is Karpathy's. This is just a window into it.

- Original microgpt: [karpathy.ai/microgpt.html](https://karpathy.ai/microgpt.html)
- Source code: [gist](https://gist.github.com/karpathy)
- The micrograd video (2.5 hours, worth every minute): [youtube](https://www.youtube.com/watch?v=VMj-3S1tku0)
