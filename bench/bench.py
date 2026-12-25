"""Compare KVLM with Ollama on the same model file, prompts and GPU.

    python bench/bench.py <config> [<config> ...] [--runs 3] [--max 384] [--json out.json]

Configs: kvlm-plain, kvlm (DFlash 2), each with an optional -f16 or -q4 suffix,
         ollama-plain, ollama-draft4 (its default), ollama-draft8, ollama-draft15.
Ollama models are made with:
    ollama create kvlm-lfm3-q4 -f Modelfile         FROM <LFM3-1.7B-QAD-Q4_0.gguf>
    ollama create kvlm-lfm3-q4-draft -f Modelfile   the same, plus DRAFT <LFM3-1.7B-DFlash2-Q4_0.gguf>

Greedy decoding. Every prompt runs several times; the run with the median time counts.
Speeds are total tokens over total seconds across all prompts, as each engine reports them.
"steady" is the median run's speed as a share of the best run's, for the prompt where that is lowest.
"""

import argparse, json, os, subprocess, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
CLI = os.environ.get("KVLM_CLI", "kvlm-cli")
TEMPLATE = "<|startoftext|><|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>"


def kvlm(config, file, runs, most):
    draft = "off" if "plain" in config else "adaptive"
    kv = next((k for k in ("f16", "q4") if config.endswith(k)), "q8")
    out = subprocess.run(
        [CLI, "bench", str(file), "--draft", draft, "--kv", kv, "--runs", str(runs), "--max", str(most)],
        capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t") for line in out.splitlines()[1:]]
    return [(int(r[0]), int(r[2]), float(r[3]), int(r[4]), float(r[5])) for r in rows]


def ollama(config, file, runs, most):
    options = dict(temperature=0, repeat_penalty=1.0, num_ctx=8192)
    model = "kvlm-lfm3-q4"
    if "draft" in config:
        model += "-draft"
        options["draft_num_predict"] = int(config.split("draft")[1])

    def ask(text, most=most):
        body = dict(model=model, prompt=TEMPLATE.format(text), raw=True, stream=False,
                    options=options | dict(num_predict=most))
        request = urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(request, timeout=300))

    ask("Count from one to fifty.")
    rows = []
    for i, prompt in enumerate(p for p in file.read_text(encoding="utf8").splitlines() if p.strip()):
        for run in range(runs):
            r = ask(prompt)
            # Ollama serves a repeated prompt from its cache, so only the first run counts for reading.
            read = rows[-1][2] if run else r["prompt_eval_duration"] / 1e9
            rows.append((i, r["prompt_eval_count"], read, r["eval_count"], r["eval_duration"] / 1e9))
    return rows


def speed(rows, tokens, seconds):
    """Total tokens per second over the median run of every prompt."""
    n = t = 0
    for i in sorted({r[0] for r in rows}):
        mine = sorted((r for r in rows if r[0] == i), key=lambda r: r[seconds])
        n, t = n + mine[len(mine) // 2][tokens], t + mine[len(mine) // 2][seconds]
    return n / t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--file", type=Path, default=HERE / "prompts.txt")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max", type=int, default=384)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    results = {}
    for c in a.configs:
        rows = (kvlm if c.startswith("kvlm") else ollama)(c, a.file, a.runs, a.max)
        each = [speed([r for r in rows if r[0] == i], 3, 4) for i in sorted({r[0] for r in rows})]
        steady = min(min(x) / sorted(x)[len(x) // 2] for i in {r[0] for r in rows} for x in [[r[4] for r in rows if r[0] == i]])
        results[c] = dict(steady=steady, decode=speed(rows, 3, 4), prompt=speed(rows, 1, 2), each=each, rows=rows)
        print(f"{c:16} writing {results[c]['decode']:6.1f} tok/s   prompt {results[c]['prompt']:7.0f} tok/s   "
              f"steady {steady:4.0%}   " + " ".join(f"{x:.0f}" for x in each), flush=True)
    if a.json:
        old = json.loads(a.json.read_text()) if a.json.exists() else {}
        a.json.write_text(json.dumps(old | results))
