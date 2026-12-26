# KVLM

A small, fast engine for running a language model on your own GPU, with a desktop app that shows what the engine is doing while it writes. It is written in Rust. One set of GPU kernels runs on Windows through Vulkan and on Apple silicon through Metal.

![A finished reply, with the engine panel on the right](docs/images/chat-light.png)

Its default model is [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) by LiquidAI in 4-bit form, together with its DFlash 2 drafter. It also runs Qwen3 and Gemma 3 models that you already have in Ollama. KVLM does not wrap another engine: file loading, tokenizer, kernels, cache and decoding loop are all in this repository.

## Download

Get the latest version from [Releases](https://github.com/ankit1063/KVLM/releases/latest).

| Computer | File | Needs |
| --- | --- | --- |
| Windows 10 or 11 | `kvlm-windows-x86_64.zip` | An NVIDIA, AMD or Intel GPU with a current driver (Vulkan) and about 2 GB of free graphics memory |
| Mac with Apple silicon | the `.dmg` file | macOS 13 or later |

Unpack or open it and start KVLM. On first start the app downloads the model (1.28 GB) from Hugging Face. After that it works offline, and nothing you type leaves your computer.

The downloads are not signed with a paid developer certificate, so both systems warn you the first time. On Windows choose **More info**, then **Run anyway**. On a Mac open **System Settings, Privacy & Security** and choose **Open Anyway**.

## What the app shows

- **Rounds.** Each column is one round of speculative decoding: blue tokens were drafted by the small model and kept, the amber one was written by the large model.
- **Speed** of writing and of reading the prompt, and the time to the first token.
- **Tokens** in the reply: prompt tokens reused from the cache, read while you typed, newly read, spent on thinking, and in the answer.
- **Graphics memory**, split into model, drafter, conversation cache, short-term state and working space.
- **Puzzle answers** from small exact networks, described below.
- **The model's reasoning**, live, folded away once the answer starts.
- **Settings** for thinking, drafting, puzzle networks, cache precision and temperature.

![The model thinking, dark theme](docs/images/thinking-dark.png)

## Benchmarks

Measured on 26 December 2026 against Ollama 0.40.24, with the same model file, the same drafter and the same prompts, on a laptop with an NVIDIA RTX 4070 (8 GB), an Intel i7-14700HX and Windows 11. Decoding is greedy, replies are up to 384 tokens long, and KVLM uses its default 8-bit cache.

**Writing speed**, in tokens per second. Higher is better.

| | KVLM | Ollama | Difference |
| --- | --- | --- | --- |
| Short prompts, DFlash 2 | **320** | 259 | +24% |
| Short prompts, no drafting | **198** | 177 | +12% |
| Prompts of 2,100 to 2,500 tokens, DFlash 2 | **485** | 446 | +9% |
| Prompts of 2,100 to 2,500 tokens, no drafting | **197** | 183 | +8% |

**Reading speed** for prompts of 2,100 to 2,500 tokens, in tokens per second.

| | KVLM | Ollama |
| --- | --- | --- |
| No drafting | 5,892 | **12,076** |
| DFlash 2 | 5,543 | **11,035** |

What to know about these numbers:

- Ollama reads long prompts about twice as fast. For 2,500 tokens that is 0.2 seconds against 0.4.
- Ollama drafts 4 tokens at a time by default and reached 244 tokens per second that way. The table uses 15, its best setting.
- Drafting helps most where text is predictable. Over the eight short prompts KVLM ranged from 176 to 630 tokens per second, and on one of them, explaining why the sky is blue, Ollama was faster (220 against 176).
- The sample is small: eight short prompts, run at least twice each, and three long ones, run once each. Treat differences below about 10% as close to a tie.
- Speeds are totals over all prompts, using each engine's own timing. The laptop was in normal use with a file sync running. In an earlier run of a previous build, with less going on, both engines were faster: 369 against 302 with DFlash 2.
- These runs were made before copied drafts (below) were added. They leave ordinary replies about as fast as before.
- This compares KVLM with Ollama only. Other engines were not measured.

Run it yourself with [`bench/bench.py`](bench/bench.py), which also explains how to set up the Ollama models.

## How it works

**Speculative decoding with DFlash 2.** A small drafter proposes 15 tokens at once. The large model checks them in a single pass and keeps the longest prefix it agrees with, plus one token of its own. With greedy decoding the text is exactly the text the large model writes alone. When a passage is hard to draft, KVLM measures that drafting does not pay and switches to plain decoding for a while.

**Drafts copied from earlier text.** When a reply repeats something already in the conversation, the best draft is the text itself. In every round the GPU searches the whole context for an earlier occurrence of the last 8 to 32 tokens. If there is one, KVLM proposes what followed it then and skips the drafter. The large model checks the copy like any other draft. After a copy that turns out mostly wrong, only a match of 32 tokens is trusted until one works out again. The idea comes from [Strata](https://github.com/niko1221/strata); the search on the GPU is our own.

Speed on the RTX 4070 in tokens per second, best of three runs, replies of up to 500 tokens, one prompt per task. The text was identical in all eight.

| Task | DFlash 2 only | With copies | Difference |
| --- | --- | --- | --- |
| Rename a field in 3,000 characters of code | 1,399 | 1,778 | +27% |
| Correct the spelling of a text | 1,063 | 1,310 | +23% |
| Quote sentences from a text | 938 | 1,094 | +17% |
| Summarise, JSON, new code, explanation, story | 264 to 679 | 264 to 671 | -2% to 0% |

**A smaller KV cache.** Keys and values are stored in 16, 8 or 4 bits, with one scale per 32 values. The 4-bit format first applies a Walsh-Hadamard rotation, which spreads outliers so that 15 levels lose less. Follow-up messages reuse the cache instead of reading the conversation again.

**Integer kernels.** Activations are quantised to 8 bits in blocks that line up with the weight blocks, so matrix products use the GPU's packed dot product. Weights are interleaved over 32 rows. The attention kernel never stores a score matrix: it folds the softmax into its scan of the context, and up to 16 tokens share every key they read.

**One-pass attention on NVIDIA's matrix units.** When a GPU offers cooperative matrices that work across a whole workgroup, KVLM reads prompts with them: one workgroup takes 64 tokens by 64 positions of a head. How the keys and values are loaded matters most. The usual load goes through the GPU's small shared memory, which limits how many groups run at once; a load by tensor layout does not. For Qwen3 4B this cut attention from 19 to 13 ms per 256 tokens at 2,048 tokens of context. Other GPUs use the integer kernels.

**Reading while you type.** Paste a long text into the app and the model starts to read it at once, one block of 256 tokens at a time, while you write your question. Only the part that further typing cannot change is read. Sending the message interrupts it after the current block, and whatever was read stays in the cache. If you wait until it is done, the first token comes almost at once. Measured once per model on the RTX 4070 with about 3,500 tokens:

| Model | First token, text read after sending | Text read while typing |
| --- | --- | --- |
| LFM3 1.7B | 320 ms | 13 ms |
| Qwen3 4B | 870 ms | 32 ms |
| Gemma 3 4B | 745 ms | 28 ms |

The total work is the same, and a little more if you delete the text again. Replies can differ in wording, because reading in different blocks rounds differently (`examples/ahead.rs`).

**The GPU is never idle.** Up to three steps are queued ahead. Accepting drafted tokens happens on the GPU, so a step does not wait for the CPU.

### Cache precision

Measured over 250 positions of one long English document, a small sample, against the 16-bit cache:

| Cache | Memory for the test | Same most likely token | KL divergence |
| --- | --- | --- | --- |
| 16-bit | 94 MB | 100% | 0 |
| 8-bit (default) | 50 MB | 97.6% | 0.0014 |
| 4-bit | 26 MB | 93.6% | 0.021 |

## Puzzles, solved exactly

Small language models are poor at puzzles. In a quick trial LFM3 1.7B got 3 of 5 parities of 24 bits right, 3 of 5 shortest paths in graphs of 12 nodes, and failed the one Sudoku it was given.

KVLM therefore includes eleven transformers from [LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP), a research project in which the weights were written by hand instead of trained. Each is a single block that loops until the puzzle is solved. Type or paste one of these puzzles into the chat and the matching network answers:

| Puzzle | What to write |
| --- | --- |
| Maze, up to 128 x 128 | Rows of `#` for walls, spaces or dots for open cells, one `S` and one `G` |
| Sudoku | Nine rows, or 81 characters in one line, with `0` or `.` for empty cells |
| Tower of Hanoi, up to 20 disks | `Solve the Tower of Hanoi with 4 disks` |
| Checker jumping, up to 40 per side | `Solve checker jumping with 3 checkers` |
| Parity | `What is the parity of 0110101?` |
| Shortest path in a graph, nodes 0 to 63 | `0>1 1>2 2>3 5>0 ? 0 3` |
| Chain of assignments | `x3 = 7; x5 = x3 + 4; ? x5` |
| Boolean expression | `not (True and False) or False` |
| Closing brackets | `Close the brackets: [ { (` |

Ordinary code checks every answer before you see it. If the check fails, the language model replies instead. The networks run on the CPU and need no extra download. Twelve random Sudokus with 28 givens took under 0.1 seconds each and a hard one from the project 0.6, a random 30 x 30 maze 0.06, and 16 disks of Hanoi (65,535 moves) 0.24. Sudokus that need much more searching can take far longer; press **Stop** to give up.

Two more networks, `web_of_lies` and `shuffled_objects`, only understand the exact wording of their benchmark, so they are on the command line and not in the chat.

These networks do not make the language model faster. The Rust version gave the same output as the project's own Python runner on all 173 random inputs tried, across ten of the networks. The eleventh, Sudoku, was not compared that way, but solved its example and twelve random puzzles.

## What was tested

| | Windows, NVIDIA RTX 4070 | Windows, Intel UHD | Apple silicon |
| --- | --- | --- | --- |
| App opens and answers | Yes | Not tested | Not tested |
| Engine writes correct text | Yes | Yes | Not yet confirmed |
| Speculative text equals plain text (greedy) | 18 of 18 replies | 1 of 1 | 1 of 1 |
| Speed measured | Yes | 41 tokens per second in one short reply | Not on a real Mac |
| Local server | Yes | Not tested | Not tested |

The Apple silicon column comes from one of GitHub's virtual Macs. Its virtual GPU wrote 27 tokens per second, which says little about a real Mac. Nobody has opened the Mac app yet.

The tokenizer agrees with llama.cpp on 841 of 842 test texts. The one difference is on purpose: a `<think>` typed by the user stays plain text. AMD GPUs have not been tested.

The server was tested with the `ollama` program 0.40.24 and the Python libraries `ollama` 0.4.7 and `openai` 1.68.2. In ten requests that offered two tools, eight of which needed one, the model chose correctly every time. The prompts match the model's own chat template exactly in the 14 variants compared.

## Command line

`kvlm-cli` is the engine without the window.

```
kvlm-cli download
kvlm-cli run "Explain what a hash map is"
kvlm-cli run --kv q4 --draft off --no-think "Name three rivers"
kvlm-cli solve "Solve the Tower of Hanoi with 4 disks"
kvlm-cli solve maze.txt
kvlm-cli devices
kvlm-cli models
kvlm-cli run --model qwen3:4b "Name three rivers"
kvlm-cli bench bench/short.txt
kvlm-cli serve
```

### Use KVLM in place of Ollama

`kvlm-cli serve` speaks [Ollama's API](https://github.com/ollama/ollama/blob/main/docs/api.md) on Ollama's port, so programs made for Ollama can use KVLM without changes. The address is `http://127.0.0.1:11434` and the model is `lfm3:1.7b`. If Ollama is running and has that port, KVLM takes 11435 and says so; `--port` picks another.

```
curl http://127.0.0.1:11434/api/chat -d "{\"model\": \"lfm3:1.7b\", \"messages\": [{\"role\": \"user\", \"content\": \"Name three rivers\"}]}"
```

Even the `ollama` program works with it: `ollama run lfm3:1.7b`, `list`, `ps` and `show`. If KVLM is on 11435, set `OLLAMA_HOST=127.0.0.1:11435` first.

| Address | What it does |
| --- | --- |
| `POST /api/chat`, `POST /api/generate` | Write text, streamed or whole, with thinking and timings. `/api/chat` also calls tools. |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | Describe the model and the server |
| `POST /api/pull` | Succeeds for `lfm3:1.7b`, which is already there |
| `POST /v1/chat/completions`, `GET /v1/models` | The OpenAI API, as Ollama offers it. Any key works. |

Supported options are `temperature`, `top_k`, `top_p`, `repeat_penalty`, `seed`, `num_predict` and `stop`. The context grows as needed, so `num_ctx` has no effect. Other options are ignored, and the server's log names them for `/api` requests.

What differs from Ollama:

- One model is in memory at a time.
- Images, enforced JSON output, embeddings and the `context` field of `/api/generate` are refused with an error.
- `tool_choice` can switch tools off but cannot force a call.
- Only programs on your own computer can connect, and websites are turned away.
- Replies are written one at a time. Further requests wait.

The log shows the time, result, duration and address of each request, never its text.

## Build from source

You need a current stable [Rust](https://rustup.rs) toolchain.

```
cargo run --release -p kvlm-app
cargo test --release -p kvlm-core --lib
```

| Folder | Contents |
| --- | --- |
| `crates/kvlm-core` | The engine: GGUF reader, tokenizer, WGSL kernels, cache, sampling, DFlash 2 loop, model download |
| `crates/kvlm-app` | The desktop app, built with [Rune](https://github.com/anomalyco/rune) |
| `crates/kvlm-cli` | The command line tool |
| `bench` | The benchmark script and its prompts |

Developer tools check the engine. `gpucheck` compares the GPU's logits with a plain CPU implementation and times every kernel. `lookup` measures what copied drafts gain. `selftest` checks that speculative and plain decoding agree, that follow-up messages reuse the cache correctly, and how much each cache format loses.

## Long prompts on disk

After a reply to a prompt with 512 or more new tokens, KVLM writes the model's cache to
`.kvlm/prompts` in your home folder. A later prompt that starts with the same text loads it
instead of reading the text again, even after a restart. Measured on an RTX 4070 Laptop with a WD
SN560 NVMe drive, after a restart and with the file no longer in Windows' memory:

| Model | Prompt | Read it | Same prompt from disk | Another short question about it |
|---|---:|---:|---:|---:|
| LFM3 1.7B | 3,874 tokens | 379 ms | 69 ms | 107 ms |
| Qwen3 4B | 3,791 tokens | 1,125 ms | 201 ms | 218 ms |
| Gemma 3 4B | 4,190 tokens | 878 ms | 98 ms | 102 ms |

The times are to the first token, one run each. The reply is the same, token for token, as with the
cache still in memory (`examples/disk.rs`). A new text is not read any faster.

**The files contain the text of your prompts, unencrypted.** They take up to 4 GB in all, and the
ones not used for longest are deleted first. Delete the folder to remove them. `--no-disk` turns
this off in the command line tool and the server; the app has no switch for it yet.

## Limits

- Tested models are LFM3 1.7B, Qwen3 (1.7B, 4B, 8B) and Gemma 3 (1B, 4B). There is code for Llama and Mistral files, but it has never been run on one. Models must fit in graphics memory.
- Only LFM3 has a drafter. The other models draft only by copying earlier text.
- With Qwen3 1.7B the 4-bit cache loses much quality (KL divergence 0.31). Keep the default 8 bits there.
- The server is part of the command line tool, not of the app.
- One conversation at a time. Chats are not saved when you close the app.

## Credits

- [LiquidAI](https://huggingface.co/LiquidAI) for LFM3 1.7B and its DFlash 2 drafter. The weights are under the LFM Open License v1.0, which limits commercial use by companies above a revenue threshold. Read it before using the model at work.
- [samir-vllm](https://github.com/samir-sarwar/samir-vllm) and its video series, for how an inference engine is put together.
- [LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP) by Abdelrahman Elsayed, Ahmed Heakl and co-authors ([paper](https://arxiv.org/abs/2612.41432)), for the puzzle networks. Their weights are included unchanged under the MIT License.
- [neuralsplice](https://github.com/joshuaswarren/neuralsplice), for the idea of measuring whether drafting pays and backing off when it does not.
- [Strata](https://github.com/niko1221/strata) by Niko1221 and contributors (MIT), for drafting by looking up repeated text, for distrusting copies after a failure, and for the example of serving local programs. No code was copied.
- [Ollama](https://github.com/ollama/ollama) (MIT), whose API the server follows. The server's code is our own.
- [QuaRot](https://arxiv.org/abs/2404.00456), for rotating values before low-bit quantisation.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), which defines the GGUF format, served as a reference for correct output, and showed which matrix shapes and tensor loads work well on NVIDIA GPUs. No code was copied.
- [Rune](https://github.com/anomalyco/rune), the UI framework.

KVLM's own code is under the [MIT License](LICENSE).
