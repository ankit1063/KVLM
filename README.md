# KVLM

A small, fast engine for running a language model on your own GPU, with a desktop app that shows what the engine is doing while it writes. It is written in Rust. One set of GPU kernels runs on Windows through Vulkan and on Apple silicon through Metal.

![A finished reply, with the engine panel on the right](docs/images/chat-light.png)

Its default model is [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) by LiquidAI in 4-bit form, together with its DFlash 2 drafter. It also runs Qwen3 and Gemma 3 models that you already have in Ollama, Muse Glimmer 1.5 30B split between the graphics card and the processor, and LoopRes. KVLM does not wrap another engine: file loading, tokenizer, kernels, cache and decoding loop are all in this repository.

## Download

Get the latest version from [Releases](https://github.com/ankit1063/KVLM/releases/latest).

| Computer | File | Needs |
| --- | --- | --- |
| Windows 10 or 11 | `kvlm-windows-x86_64.zip` | An NVIDIA, AMD or Intel GPU with a current driver (Vulkan) and about 2 GB of free graphics memory |
| Mac with Apple silicon | the `.dmg` file | macOS 13 or later |

The Mac app is built automatically and has not been tried on a real Mac yet.

Unpack or open it and start KVLM. On first start the app downloads the model (1.28 GB) from Hugging Face. After that it works offline, and nothing you type leaves your computer.

The downloads are not signed with a paid developer certificate, so both systems warn you the first time. On Windows choose **More info**, then **Run anyway**. On a Mac open **System Settings, Privacy & Security** and choose **Open Anyway**.

## What the app shows

- **Rounds.** Each column is one round of speculative decoding: blue tokens were drafted by the small model and kept, the amber one was written by the large model.
- **Speed** of writing and of reading the prompt, and the time to the first token.
- **Tokens** in the reply: prompt tokens reused from the cache, read while you typed, newly read, spent on thinking, and in the answer.
- **Graphics memory**, split into model, drafter, conversation cache, short-term state and working space.
- **Puzzle answers** from small exact networks, described below.
- **The model's reasoning**, live, folded away once the answer starts.
- **What it remembers** from earlier chats, with buttons to delete facts or switch the memory off.
- **Settings** for thinking, drafting, puzzle networks, cache precision and temperature.

![The model thinking, dark theme](docs/images/thinking-dark.png)

Memory between chats: the model noted diet, work and dog by itself, and uses them in its answers. The notes stay on the computer.

![A reply that uses what KVLM remembers, with the list of facts in the panel](docs/images/memory.png)

## Benchmarks

> **Correction, 26 December 2026:** the numbers for Ollama and llama.cpp below are too low. Windows slows programs that run in the background, and KVLM switches that off for itself. The other two ran slowed. In a check with Gemma 3 1B, llama.cpp wrote 12% faster and read short questions over 50% faster without the slowdown. Everything is being measured again with all programs at full speed. The Muse Glimmer table is not affected.

Measured on 26 December 2026 against Ollama 0.40.24 and the llama.cpp server that comes with it (CUDA), on a laptop with an NVIDIA RTX 4070 (8 GB, driver 621.47), an Intel i7-14700HX and Windows 11. All three read the same model files. Decoding is greedy, KVLM uses its default 8-bit cache, and every program works for ten seconds before it is measured. Bold is the best of a row. These are interim numbers: a larger run, with more programs, will replace them.

**Writing with speculative decoding**, tokens per second over 40 different questions, replies of up to 256 tokens.

| Model | KVLM | Ollama | llama.cpp |
|---|---:|---:|---:|
| LFM3 1.7B | **376** | 270 | 246 |
| Qwen3 1.7B | 162 | **163** | **163** |
| Gemma 3 1B | 205 | **208** | **208** |
| Qwen3 4B | **117** | 83 | 82 |
| Gemma 3 4B | **81** | **81** | **81** |
| Qwen3 8B | **126** | 47 | 47 |

LFM3 has the same DFlash 2 drafter in all three programs. For Qwen3 4B (DFlash 2) and Qwen3 8B (DSpine) only KVLM used a drafter; the others ran those models as Ollama installs them, without one. Qwen3 1.7B and both Gemma models have no drafter anywhere, and KVLM only guesses by copying earlier text.

**Writing without any guessing**, the same 40 questions.

| Model | KVLM | Ollama | llama.cpp |
|---|---:|---:|---:|
| LFM3 1.7B | **200** | 189 | 174 |
| Qwen3 1.7B | 162 | 165 | **166** |
| Gemma 3 1B | **211** | 209 | 209 |
| Qwen3 4B | 78 | **83** | 82 |
| Gemma 3 4B | **82** | 81 | 81 |
| Qwen3 8B | 46 | **47** | **47** |

**Reading long prompts**, tokens per second, three prompts of about 2,100 to 2,500 tokens, median of three runs.

| Model | KVLM | Ollama | llama.cpp |
|---|---:|---:|---:|
| LFM3 1.7B | **16,382** | 8,981 | 11,114 |
| Qwen3 1.7B | 12,439 | 10,261 | **13,582** |
| Gemma 3 1B | **18,657** | 12,147 | 14,174 |
| Qwen3 4B | 5,158 | 5,129 | **5,514** |
| Gemma 3 4B | **5,915** | 4,311 | 4,619 |
| Qwen3 8B | 2,871 | 2,803 | **2,994** |

**Time to the first token** for a short question, in milliseconds, median of 40 questions. Lower is better.

| Model | KVLM | Ollama | llama.cpp |
|---|---:|---:|---:|
| LFM3 1.7B | **7.9** | 18.7 | 21.9 |
| Qwen3 1.7B | **10.1** | **10.1** | 10.2 |
| Gemma 3 1B | **6.8** | 17.1 | 29.5 |
| Qwen3 4B | 18.5 | 17.3 | **17.2** |
| Gemma 3 4B | **15.8** | 29.9 | 42.1 |
| Qwen3 8B | 29.8 | 29.2 | **27.8** |

**A model larger than the graphics memory.** Muse Glimmer 1.5 30B in 4 bits (15.7 GB) with its DFlash 2 drafter, on the 8 GB card, with part of the model on the processor:

| | KVLM | llama.cpp, best setting found |
|---|---:|---:|
| Writing, 6 prompts, tokens per second | **8.8** | 6.6 |
| Reading a prompt of 6,218 tokens, tokens per second | **718** | 277 |

**Editing a text**, tokens per second over eight tasks, such as renaming a field in code, correcting the spelling of a page or changing one row of a table. Most of such a reply already stands in the question, and KVLM copies it. llama.cpp can do that too when it is started with `--spec-type ngram-simple`. Median of two runs, up to 512 tokens.

| Model | KVLM | llama.cpp with `ngram-simple` | Ollama | llama.cpp |
|---|---:|---:|---:|---:|
| LFM3 1.7B | **771** | 323 | 555 | 489 |
| Qwen3 1.7B | **494** | 465 | 159 | 160 |
| Gemma 3 1B | **777** | 524 | 203 | 203 |
| Qwen3 4B | **169** | 124 | 80 | 79 |
| Gemma 3 4B | **680** | 440 | 78 | 78 |
| Qwen3 8B | **370** | 215 | 46 | 46 |

The programs do not always write the same reply, and new words cost far more than copied ones, so compare whole rows and not single tasks.

**neuralsplice.** On Windows its front door only passes requests on. On three earlier editing tasks with Qwen3 1.7B, llama.cpp wrote 161 tokens per second alone and 158 behind the door. Its fast part needs a specially built llama.cpp, which was not tested.

What to know about these numbers:

- KVLM wins clearly with LFM3, and in reading with LFM3 and Gemma 3. Its lead with Qwen3 4B and 8B comes from the drafter, which the others did not have. With Qwen3 1.7B, and with Gemma 3 on short questions, writing speed is a tie. Treat differences below about 5% as one.
- KVLM is behind in some rows. [LIMITATIONS.md](LIMITATIONS.md) lists them.
- Drafting helps most where text is predictable. On short maths and code questions Qwen3 8B reached 317 tokens per second with its drafter, on general ones 90, and 46 without.
- The 40 questions were run once each. The writing and reading tables were measured shortly before the last speed fix for short questions, which the last table includes.

Run it yourself with [`bench/bench.py`](bench/bench.py), which also explains how to set up the other programs.

## How it works

**Speculative decoding with DFlash 2.** A small drafter proposes 15 tokens at once. The large model checks them in a single pass and keeps the longest prefix it agrees with, plus one token of its own. With greedy decoding the text is exactly the text the large model writes alone. When a passage is hard to draft, KVLM measures that drafting does not pay and switches to plain decoding for a while.

**Drafts copied from earlier text.** When a reply repeats something already in the conversation, the best draft is the text itself. In every round the GPU searches the whole context for an earlier occurrence of the last 8 to 32 tokens. If there is one, KVLM proposes what followed it then and skips the drafter. The large model checks the copy like any other draft. Models without a drafter copy after 3 repeated tokens, and 32 tokens at a time while that works. When the reply departs from the old text for a word, KVLM goes on copying right behind that word. After a copy that turns out mostly wrong, only a match of 32 tokens is trusted until one works out again. The idea comes from [Strata](https://github.com/niko1221/strata); the search on the GPU is our own.

Speed on the RTX 4070 in tokens per second, best of three runs, replies of up to 500 tokens, one prompt per task. The text was identical in all eight.

| Task | DFlash 2 only | With copies | Difference |
| --- | --- | --- | --- |
| Rename a field in 3,000 characters of code | 1,399 | 1,778 | +27% |
| Correct the spelling of a text | 1,063 | 1,310 | +23% |
| Quote sentences from a text | 938 | 1,094 | +17% |
| Summarise, JSON, new code, explanation, story | 264 to 679 | 264 to 671 | -2% to 0% |

**A smaller KV cache.** Keys and values are stored in 16, 8 or 4 bits, with one scale per 32 values. The 4-bit format first applies a Walsh-Hadamard rotation, which spreads outliers so that 15 levels lose less. Follow-up messages reuse the cache instead of reading the conversation again.

**Integer kernels.** Activations are quantised to 8 bits in blocks that line up with the weight blocks, so matrix products use the GPU's packed dot product. Weights are interleaved over 32 rows. The attention kernel never stores a score matrix: it folds the softmax into its scan of the context, and up to 16 tokens share every key they read.

**Matrix units.** On NVIDIA cards KVLM multiplies matrices on the tensor cores through Vulkan's cooperative matrices. The weights are packed so that each of the 32 lanes of a subgroup reads just the elements it holds, and nothing passes through shared memory. A block of 256 prompt tokens now takes 18 to 37% less time than with the tile layout used before. Attention over the prompt uses matrix units that work across a whole workgroup. Other GPUs use the integer kernels.

**A self-test for each card.** The first time a model runs, KVLM times its kernels for a few seconds and remembers the fastest set for this card and driver in `.kvlm/kernels.json`.

**Word choice on the GPU.** Sampling with temperature, top-k, top-p and repetition penalty also runs on the GPU, so those steps can be queued like greedy ones. With the same seed, text with and without drafting is identical.

**Drafters for other models.** `kvlm-cli convert` turns published DFlash 2 and [DSpine](https://github.com/Tencent/DSpine) drafters into small GGUF files. KVLM picks the best path through a draft, and checks only as much of it as pays off.

**Models larger than the graphics memory.** The first layers run on the processor and the rest on the card. Long prompts are read by the card alone, layer by layer.

**Loops.** [LoopRes](https://github.com/ankit1063/LoopRes) models run their middle layers several times with the same weights. KVLM runs LoopRes Qwen3 1.7B at 92 tokens per second, against 157 for plain Qwen3 1.7B. Whether its answers are better was not measured.

**Memory between chats.** After a reply, the model notes lasting facts that you state about yourself, such as your home or diet. When a new question fits one, KVLM puts it behind the question. Questions that fit nothing stay unchanged. The facts are in `.kvlm/memory.json`, unencrypted, at most 128 KB. The app shows them, deletes them and can switch the memory off. The idea comes from [MemKernel](https://github.com/flufy3d/MemKernel).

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

| | Windows, NVIDIA RTX 4070 | Windows, Intel UHD |
| --- | --- | --- |
| App opens and answers | Yes | Not tested |
| Engine writes correct text | Yes | Yes |
| Speculative text equals plain text (greedy) | 18 of 18 replies | 1 of 1 |
| Speed measured | Yes | 41 tokens per second in one short reply |
| Local server | Yes | Not tested |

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

`examples/memlab` shows what a model would remember. Other developer tools check the engine. `gpucheck` compares the GPU's logits with a plain CPU implementation and times every kernel. `lookup` measures what copied drafts gain. `selftest` checks that speculative and plain decoding agree, that follow-up messages reuse the cache correctly, and how much each cache format loses.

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
cache still in memory (`examples/disk.rs`). A new text is not read any faster. Four threads read the file ahead of the GPU, which raised the speed on this drive from 2.5 to 3.5 GB/s.

**The files contain the text of your prompts, unencrypted.** They take up to 4 GB in all, and the
ones not used for longest are deleted first. Delete the folder to remove them. `--no-disk` turns
this off in the command line tool and the server; the app has no switch for it yet.

## Limits

[LIMITATIONS.md](LIMITATIONS.md) says where KVLM is slower than others, what is missing and what was never tested.

## Credits

- [LiquidAI](https://huggingface.co/LiquidAI) for LFM3 1.7B and its DFlash 2 drafter. The weights are under the LFM Open License v1.0, which limits commercial use by companies above a revenue threshold. Read it before using the model at work.
- [samir-vllm](https://github.com/samir-sarwar/samir-vllm) and its video series, for how an inference engine is put together.
- [LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP) by Abdelrahman Elsayed, Ahmed Heakl and co-authors ([paper](https://arxiv.org/abs/2612.41432)), for the puzzle networks. Their weights are included unchanged under the MIT License.
- [neuralsplice](https://github.com/joshuaswarren/neuralsplice), for the idea of measuring whether drafting pays and backing off when it does not.
- [Strata](https://github.com/niko1221/strata) by Niko1221 and contributors (MIT), for drafting by looking up repeated text, for distrusting copies after a failure, and for the example of serving local programs. No code was copied.
- [Ollama](https://github.com/ollama/ollama) (MIT), whose API the server follows. The server's code is our own.
- [QuaRot](https://arxiv.org/abs/2404.00456), for rotating values before low-bit quantisation.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), which defines the GGUF format, served as a reference for correct output, and showed which matrix shapes and tensor loads work well on NVIDIA GPUs. No code was copied.
- [LoopRes](https://github.com/ankit1063/LoopRes) (MIT), for the looped model and its reference code.
- [MemKernel](https://github.com/flufy3d/MemKernel) (MIT), for the memory between chats.
- [DSpine](https://github.com/Tencent/DSpine) (Apache-2.0), for its drafters and how to run them.
- [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) (MIT), for issuing storage reads long before their use. No code was copied.
- [chonk.cpp](https://github.com/V3sr/chonk.cpp) (MIT) and [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), for ideas on drafting and on splitting large models.
- [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0), for tuning kernels on the user's own card.
- [openset-llm](https://github.com/opensetlabs/openset-llm) (MIT), for ideas.
- [Rune](https://github.com/anomalyco/rune), the UI framework.

KVLM's own code is under the [MIT License](LICENSE).
