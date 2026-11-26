"""
Benchmark - plain Hugging Face `generate()` vs vLLM, same model, same GPU.

Every engine generates exactly --tokens new tokens per prompt (EOS ignored) so
the comparison is fair. Each engine runs in its own subprocess so GPU memory is
fully released in between.

    python benchmarks/hf_vs_vllm.py            # ~3-5 minutes on an 8 GB laptop GPU
Outputs: results/hf_vs_vllm.json and results/hf_vs_vllm.png
NOTE: stop the vLLM server first.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TOPICS = ["GPUs", "the ocean", "Istanbul", "machine learning", "coffee", "space travel", "music", "chess"]


def make_prompts(n):
    return [f"Write a detailed short story about {TOPICS[i % len(TOPICS)]} (variant {i})." for i in range(n)]


def run_hf(n, tokens, batched):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in make_prompts(n)]
    kw = dict(max_new_tokens=tokens, min_new_tokens=tokens, do_sample=True, temperature=0.8, pad_token_id=tok.eos_token_id)

    def gen(batch):
        enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            model.generate(**enc, **kw)

    gen(texts[:1])  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if batched:
        gen(texts)
    else:
        for t in texts:
            gen([t])
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_vllm(n, tokens):
    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # no nvcc needed (see "Run the demo" in README.md)
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, gpu_memory_utilization=0.80, max_model_len=2048)
    params = SamplingParams(max_tokens=tokens, ignore_eos=True, temperature=0.8)
    msgs = [[{"role": "user", "content": p}] for p in make_prompts(n)]
    llm.chat(msgs[:1], params, use_tqdm=False)  # warm-up
    t0 = time.perf_counter()
    llm.chat(msgs, params, use_tqdm=False)
    return time.perf_counter() - t0


CASES = [
    # label,                          engine,       n prompts
    ("HF generate\n(1 at a time)",    "hf_seq",     16),
    ("HF generate\n(static batch 64)", "hf_batch",  64),
    ("vLLM\n(64 prompts)",            "vllm",       64),
    ("vLLM\n(256 prompts)",           "vllm",       256),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--worker", nargs=2, metavar=("ENGINE", "N"))
    args = ap.parse_args()

    if args.worker:  # child process: run one case, print seconds
        engine, n = args.worker[0], int(args.worker[1])
        secs = run_vllm(n, args.tokens) if engine == "vllm" else run_hf(n, args.tokens, engine == "hf_batch")
        print(f"RESULT {secs}")
        return

    rows = []
    for label, engine, n in CASES:
        print(f">> {label.replace(chr(10), ' ')} ...", flush=True)
        out = subprocess.run([sys.executable, __file__, "--tokens", str(args.tokens), "--worker", engine, str(n)],
                             capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
        if not line:
            print(out.stdout[-2000:], out.stderr[-4000:])
            sys.exit(f"case {engine} failed")
        secs = float(line[-1].split()[1])
        tps = n * args.tokens / secs
        rows.append({"label": label, "engine": engine, "prompts": n, "seconds": secs, "tok_per_s": tps})
        print(f"   {n} prompts x {args.tokens} tokens in {secs:.1f}s -> {tps:,.0f} tok/s", flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "hf_vs_vllm.json").write_text(json.dumps(rows, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = rows[0]["tok_per_s"]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    colors = ["#9aa3b5", "#9aa3b5", "#4f46e5", "#4f46e5"]
    bars = ax.bar([r["label"] for r in rows], [r["tok_per_s"] for r in rows], color=colors, width=0.6)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['tok_per_s']:,.0f} tok/s\n{r['tok_per_s'] / base:.0f}x",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("generated tokens / second")
    ax.set_title(f"{MODEL.split('/')[-1]} on one laptop GPU - output throughput", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(r["tok_per_s"] for r in rows) * 1.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "hf_vs_vllm.png")
    print(f"\nsaved {RESULTS / 'hf_vs_vllm.png'}")


if __name__ == "__main__":
    main()
