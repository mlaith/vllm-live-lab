# vLLM: fast LLM serving, demonstrated

An MLOps course project that shows **what vLLM does and why it matters**. It runs a real LLM server on
one laptop GPU, measures it, and uses it for a small ML task: zero-shot classification of customer
reviews with JSON-schema-constrained outputs.

**Stack:** vLLM 0.33 · Qwen2.5-1.5B-Instruct · RTX 4070 Laptop GPU (8 GB) · WSL2 Ubuntu 22.04

---

## What the demo does

The demo has two parts.

**Part A: terminal.** It shows vLLM itself, using only standard commands:

| Step | Command | Shows |
|---|---|---|
| A1 | `vllm serve …` | one command serves the model as an **OpenAI-compatible API** on port 8000 |
| A2 | `nvidia-smi` | vLLM reserves ~80% of GPU memory up front: model weights plus a pool of **paged KV-cache blocks** |
| A3 | `curl …/v1/models` and `curl …/v1/chat/completions` | any OpenAI client or app can talk to it over plain HTTP |
| A4 | `vllm bench serve … --max-concurrency 1`, then `… 128` | **continuous batching**: 1 user gets ~75 tok/s, 128 users get ~5,400 tok/s (~73×). The server log shows `Running: 128 reqs` |
| A5 | `curl …/metrics` | **Prometheus metrics** for monitoring in production |

**Part B: notebook** ([demo/demo.ipynb](demo/demo.ipynb)). The ML task, in Python, with the `openai` SDK:

| Section | Shows | Result |
|---|---|---|
| 0 · Connect | the notebook is a normal client of the server | |
| 1 · ML task | 48 labeled reviews → `{sentiment, topic, key_phrase}` JSON. **Structured outputs** guarantee valid JSON and labels | **96% sentiment, 98% topic accuracy**, zero-shot. Batched 1 s vs. one at a time 20 s (**~20×**) |
| 2 · Prefix caching (bonus) | three questions about the same ~3k-token document | first token **~5× faster** for the 2nd and 3rd question |

```mermaid
flowchart LR
    T[terminal: curl / vllm bench serve] -->|HTTP| V
    N[demo/demo.ipynb<br/>openai SDK] -->|/v1/chat/completions| V[vLLM server :8000<br/>Qwen2.5-1.5B-Instruct]
    V --> G[(GPU<br/>weights + paged KV cache)]
    V -->|/metrics| P[Prometheus / monitoring]
```

## Repository layout

```
├── README.md
├── requirements.txt            # Python dependencies
├── demo/
│   ├── demo.ipynb              # the demo notebook (ML task + prefix caching)
│   └── data/reviews.jsonl      # 48 labeled reviews (sentiment + topic)
├── benchmarks/
│   └── hf_vs_vllm.py           # Hugging Face generate() vs vLLM on the same GPU (the slides' main chart)
├── results/                    # benchmark output: hf_vs_vllm.json + hf_vs_vllm.png
├── slides/                     # the presentation (PDF)
└── docs/
    ├── demo_script.md          # step-by-step script for the live demo + Q&A notes
    └── backup/                 # a complete recorded run, in case the live demo fails
```

## Requirements

* **NVIDIA GPU with ≥ 8 GB VRAM** (tested on an RTX 4070 Laptop GPU, 8 GB)
* **Linux, or Windows with WSL2** (vLLM does not run natively on Windows)
* Python 3.10–3.12, a recent NVIDIA driver
* ~10 GB of disk (PyTorch + vLLM + the 3 GB model, downloaded automatically from Hugging Face)

## Setup (once)

In a Linux or WSL2 (Ubuntu) terminal after closning the repository:

```bash
python3 -m venv ~/.venvs/vllm            # or: uv venv ~/.venvs/vllm --python 3.12
source ~/.venvs/vllm/bin/activate
pip install -r requirements.txt
```

## Run the demo

Every new terminal first needs `source ~/.venvs/vllm/bin/activate`.

**Terminal 1: start the server.** Wait for `Application startup complete` (1–2 min; the first time also
downloads the model):

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0     # use vLLM's built-in sampler (FlashInfer's needs the CUDA compiler, nvcc)
export VLLM_LOG_STATS_INTERVAL=2         # print the "Running: N reqs ..." stats line every 2 s

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name demo-llm \
  --gpu-memory-utilization 0.8 \
  --max-model-len 8192 \
  --enable-prefix-caching
```

| flag | meaning |
|---|---|
| `--served-model-name demo-llm` | the model name clients use in requests |
| `--gpu-memory-utilization 0.8` | vLLM may use 80% of VRAM: weights + KV-cache blocks |
| `--max-model-len 8192` | max tokens per request (prompt + answer) |
| `--enable-prefix-caching` | reuse KV blocks of identical prompt prefixes |

**Terminal 2: Part A**, standard commands against the server:

```bash
nvidia-smi
curl localhost:8000/v1/models
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"demo-llm","messages":[{"role":"user","content":"Say hi in Turkish"}]}'

# 1 user at a time (8 requests), then 128 users at once (128 requests)
vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct --served-model-name demo-llm --dataset-name random --random-input-len 64 --random-output-len 128 --num-prompts 8 --max-concurrency 1
vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct --served-model-name demo-llm --dataset-name random --random-input-len 64 --random-output-len 128 --num-prompts 128 --max-concurrency 128

curl -s localhost:8000/metrics | grep -E "^vllm:(kv_cache_usage_perc|prefix_cache_hits_total|generation_tokens_total)"
```

While the 128-user benchmark runs, terminal 1 prints `Running: 128 reqs, … GPU KV cache usage: …%`.

**Terminal 3: Part B**, the notebook:

```bash
cd demo
jupyter lab demo.ipynb          # on WSL, open the printed http://localhost:8888/lab?token=… 
```


## Benchmark: Hugging Face vs. vLLM

Stop the vLLM server first, because this script needs the whole GPU. It takes a few minutes:

```bash
python benchmarks/hf_vs_vllm.py
```

Results on an RTX 4070 Laptop GPU (8 GB), Qwen2.5-1.5B-Instruct, 128 output tokens per request:

| setup | output throughput | vs. HF one-at-a-time |
|---|---|---|
| Hugging Face `generate()`, 1 request at a time | 23 tok/s | 1× |
| Hugging Face `generate()`, static batch of 64 | 758 tok/s | 33× |
| **vLLM**, 64 prompts | **3,921 tok/s** | **170×** |
| **vLLM**, 256 prompts | **8,502 tok/s** | **370×** |

![hf vs vllm](results/hf_vs_vllm.png)

And with the server running, `vllm bench serve` (Part A) gave **75 tok/s for 1 user vs. 5,438 tok/s for
128 users at once (73×)**. See [docs/backup/terminal_demo.txt](docs/backup/terminal_demo.txt).

## Backup (if the live demo fails)

[docs/backup/](docs/backup/) contains a complete recorded run on the same laptop:

* `terminal_demo.txt`: the Part A commands with their real output
* `server_log.txt`: what the server printed meanwhile (`Running: 128 reqs …`)
* `demo_executed.html`: the executed notebook. It opens in any browser
* `notebook_*.png`: one screenshot per notebook section

## Troubleshooting

| problem | fix |
|---|---|
| `CUDA out of memory` at startup | lower `--gpu-memory-utilization` (e.g. `0.7`) or `--max-model-len`, or use `Qwen/Qwen2.5-0.5B-Instruct` |
| `vllm: command not found` | `source ~/.venvs/vllm/bin/activate` |
| `Connection refused` | is the server still running in terminal 1? `curl localhost:8000/health` |
| `RuntimeError: Could not find nvcc` | you forgot `export VLLM_USE_FLASHINFER_SAMPLER=0` before `vllm serve` |
| first start is slow | the model downloads once to `~/.cache/huggingface`; compilation is cached after the first run |

## References

* Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. https://arxiv.org/abs/2309.06180
* vLLM docs: https://docs.vllm.ai
* vLLM GitHub: https://github.com/vllm-project/vllm
