<div align="center">

# KVLM

**A fast engine for running language models on your own graphics card.**<br>
Written in Rust, with a desktop app that shows what the engine does while it writes.

[![Build](https://github.com/ankit1063/KVLM/actions/workflows/build.yml/badge.svg)](https://github.com/ankit1063/KVLM/actions/workflows/build.yml)
![Windows and Mac](https://img.shields.io/badge/runs%20on-Windows%20%7C%20Apple%20silicon-257de0)
![Rust](https://img.shields.io/badge/written%20in-Rust-e76624)
[![MIT License](https://img.shields.io/badge/license-MIT-00a888)](LICENSE)

[Muse Glimmer 30B](#a-30b-model-on-an-8-gb-laptop-card) · [Download](#download) · [Screenshots](#screenshots) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Use it like Ollama](#use-kvlm-in-place-of-ollama) · [Limits](LIMITATIONS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/multipliers-dark.svg">
  <img src="docs/images/multipliers-light.svg" width="100%" alt="KVLM is up to 9.9 times as fast as Ollama. Editing a text: 9.9 times, Gemma 3 4B. Writing answers: 2.6 times, Qwen3 8B. Reading a long prompt: 2.6 times as fast as llama.cpp, Muse Glimmer 1.5 30B. First word: 2.2 times as quick, LFM3 1.7B.">
</picture>

<sub>KVLM's best result for each task, measured on a laptop RTX 4070 with the same model files. Against Ollama over all six models: editing 1.5 to 9.9 times as fast, writing 1.0 to 2.6 times.<br>Reading long prompts with Qwen3 is slower than in llama.cpp. <a href="#benchmarks">All numbers</a></sub>

</div>

## A 30B model on an 8 GB laptop card

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/muse-glimmer-dark.svg">
  <img src="docs/images/muse-glimmer-light.svg" width="100%" alt="Muse Glimmer 1.5 30B: writing and reading speed of KVLM, llama.cpp and Strata. The numbers are in the table below.">
</picture>

Muse Glimmer 1.5 30B takes 15.7 GB in 4 bits, about twice the memory of the card. KVLM runs part of it on the processor and the rest on the card.

| Tokens per second                |    KVLM | llama.cpp | Strata | KVLM against llama.cpp |
| -------------------------------- | ------: | --------: | -----: | ---------------------: |
| Writing, six prompts             | **8.8** |       6.6 |    3.4 |      1.3 times as fast |
| Reading a prompt of 6,218 tokens | **718** |       277 |      – |      2.6 times as fast |

Measured on 26 December 2026. KVLM and llama.cpp used the model's DFlash 2 drafter, llama.cpp with the best settings found. Strata ran with its automatic settings, which leave the drafter off on a card of this size; its reading of the long prompt was not measured.

## The same question, side by side

<div align="center">

<img src="docs/images/race-lfm3-1.7b.gif" width="100%" alt="KVLM, llama.cpp and Ollama answer the same question with LFM3 1.7B, side by side">

<sub>A recording, replayed in real time. Each program had the laptop to itself. The replies differ in length, so compare the tokens per second.<br>
More races: <a href="docs/images/race-qwen3-1.7b.gif">Qwen3 1.7B</a> · <a href="docs/images/race-qwen3-4b.gif">Qwen3 4B</a> · <a href="docs/images/race-gemma3-4b.gif">Gemma 3 4B</a></sub>

</div>

## At a glance

| Feature                      | What it does                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Fast writing**             | A small helper model drafts, the large one checks. Text that repeats is copied, up to 32 tokens at a time. |
| **Long prompts**             | Reads them on the matrix units of NVIDIA cards, keeps them on disk, and starts while you are still typing. |
| **Large models**             | Runs Muse Glimmer 1.5 30B on an 8 GB card, shared with the processor.                                      |
| **Memory between chats**     | Notes lasting facts about you, on your computer only. You can see and delete each one.                     |
| **Works with your programs** | Speaks Ollama's API and OpenAI's, with tool calls.                                                         |
| **Its own engine**           | File loading, tokenizer, kernels, cache and decoding are all in this repository. It is not a wrapper.      |

**Models:** [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) by LiquidAI in 4 bits, with its DFlash 2 drafter, is the default. KVLM also runs Qwen3 and Gemma 3 models that you already have in Ollama, Muse Glimmer 1.5 30B, and LoopRes.

## Download

Get the latest version from [Releases](https://github.com/ankit1063/KVLM/releases/latest).

| Computer                   | File                      | Needs                                                                                               |
| -------------------------- | ------------------------- | --------------------------------------------------------------------------------------------------- |
| **Windows 10 or 11**       | `kvlm-windows-x86_64.zip` | An NVIDIA, AMD or Intel graphics card with a current driver (Vulkan), about 2 GB of its memory free |
| **Mac with Apple silicon** | `KVLM-macos-arm64.dmg`    | macOS 13 or later. Built automatically, not yet tried on a real Mac.                                |

1. Unpack or open the file and start KVLM.
2. On first start it downloads the model (1.28 GB) from Hugging Face. After that it works offline, and nothing you type leaves your computer.

> [!NOTE]
> The downloads are not signed with a paid developer certificate, so both systems warn you the first time. On Windows choose **More info**, then **Run anyway**. On a Mac open **System Settings, Privacy & Security** and choose **Open Anyway**.

## Screenshots

<table>
<tr>
<td width="50%" valign="top"><a href="docs/images/chat-light.png"><img src="docs/images/chat-light.png" alt="A finished reply in the light theme"></a><br><sub><b>A finished reply.</b> The panel on the right shows how it was made.</sub></td>
<td width="50%" valign="top"><a href="docs/images/chat-dark.png"><img src="docs/images/chat-dark.png" alt="The same chat in the dark theme"></a><br><sub><b>Dark theme.</b> KVLM follows your system.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/images/thinking-dark.png"><img src="docs/images/thinking-dark.png" alt="The model thinking"></a><br><sub><b>Thinking, live.</b> It folds away when the answer starts.</sub></td>
<td width="50%" valign="top"><a href="docs/images/models.png"><img src="docs/images/models.png" alt="The list of models"></a><br><sub><b>Choose a model.</b> Models that Ollama has downloaded show up by themselves.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/images/pasted.png"><img src="docs/images/pasted.png" alt="A long pasted text with a question"></a><br><sub><b>A long text.</b> KVLM reads it while you type your question.</sub></td>
<td width="50%" valign="top"><a href="docs/images/start.png"><img src="docs/images/start.png" alt="An empty chat with example questions"></a><br><sub><b>A new chat.</b> Pick an example or ask your own question.</sub></td>
</tr>
</table>

**Memory between chats.** The model noted diet, work and dog by itself, and uses them in its answers.

<img src="docs/images/memory.png" width="100%" alt="A reply that uses what KVLM remembers, with the list of facts in the panel">

### What the panel shows

| Part                     | What you see                                                                                               |
| ------------------------ | ---------------------------------------------------------------------------------------------------------- |
| **Rounds**               | Each column is one round. Blue tokens were drafted and kept, the amber one was written by the large model. |
| **Speed**                | Writing, reading the prompt, and the time to the first token                                               |
| **Tokens**               | Reused from the cache, read while you typed, newly read, spent on thinking, and in the answer              |
| **Graphics memory**      | Model, drafter, conversation cache, short-term state and working space                                     |
| **Memory between chats** | Every fact KVLM remembers, with a button to delete it                                                      |
| **Settings**             | Drafting, puzzle networks, cache precision and temperature                                                 |

## Benchmarks

Six models that fit on the card. The larger Muse Glimmer 1.5 30B is [at the top of this page](#a-30b-model-on-an-8-gb-laptop-card).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="100%" alt="Bar chart of the writing speed of KVLM, Ollama and llama.cpp with six models. The numbers are in the first table.">
</picture>

Measured on 26 December 2026. **Bold** is the best of a row. A dash means that the program cannot run the model, or was not measured with it.

### Writing

Tokens per second over 40 different questions, replies of up to 256 tokens.

| Model      |    KVLM |  Ollama | llama.cpp | Magnitude |
| ---------- | ------: | ------: | --------: | --------: |
| LFM3 1.7B  | **368** |     261 |       239 |       207 |
| Qwen3 1.7B | **166** | **166** |   **166** |         – |
| Gemma 3 1B | **209** |     207 |       208 |         – |
| Qwen3 4B   | **110** |      82 |        82 |         – |
| Gemma 3 4B |  **82** |      80 |        80 |         – |
| Qwen3 8B   | **122** |      47 |        47 |         – |

LFM3 has the same DFlash 2 drafter in KVLM, Ollama and llama.cpp; Magnitude does not accept that file. For Qwen3 4B (DFlash 2) and Qwen3 8B (DSpine) only KVLM used a drafter. The others ran those models as Ollama installs them, without one. The remaining models have no drafter anywhere.

### Editing a text

Tokens per second over eight tasks, such as renaming a field in code or changing one row of a table. Most of such a reply already stands in the question, and KVLM copies it. llama.cpp can do that too when started with `--spec-type ngram-simple`.

| Model      |    KVLM | llama.cpp with `ngram-simple` | Ollama | llama.cpp | neuralsplice | Magnitude |
| ---------- | ------: | ----------------------------: | -----: | --------: | -----------: | --------: |
| LFM3 1.7B  | **788** |                           325 |    532 |       473 |          175 |       205 |
| Qwen3 1.7B | **511** |                           466 |    161 |       160 |          157 |         – |
| Gemma 3 1B | **812** |                           534 |    204 |       204 |            – |         – |
| Qwen3 4B   | **174** |                           125 |     80 |        80 |            – |         – |
| Gemma 3 4B | **782** |                           436 |     79 |        79 |            – |         – |
| Qwen3 8B   | **388** |                           219 |     46 |        46 |            – |         – |

### Reading long prompts

Tokens per second, three prompts of about 800, 1,800 and 2,200 to 2,600 tokens, taken together. The first column is KVLM's first full benchmark, from the morning of the same day. KVLM and llama.cpp were measured again after the last change to KVLM, Ollama and Magnitude a few hours before.

| Model      | KVLM, first version |       KVLM | Ollama |  llama.cpp | Magnitude |
| ---------- | ------------------: | ---------: | -----: | ---------: | --------: |
| LFM3 1.7B  |              10,600 | **15,973** | 11,483 |     10,963 |     9,954 |
| Qwen3 1.7B |               8,100 |     12,538 | 10,312 | **13,638** |         – |
| Gemma 3 1B |                   – | **18,997** | 12,540 |     15,364 |         – |
| Qwen3 4B   |               3,350 |      4,824 |  4,829 |  **5,294** |         – |
| Gemma 3 4B |               4,770 |  **5,788** |  4,419 |      4,575 |         – |
| Qwen3 8B   |                   – |      2,811 |  2,887 |  **3,007** |         – |

One prompt of 6,200 to 6,700 tokens, depending on the model:

| Model      |       KVLM | Ollama |  llama.cpp |
| ---------- | ---------: | -----: | ---------: |
| LFM3 1.7B  | **15,353** | 11,796 |     12,348 |
| Qwen3 1.7B |     10,507 | 10,905 | **11,571** |
| Gemma 3 1B |     17,395 | 15,684 | **17,910** |
| Qwen3 4B   |      4,221 |  4,286 |  **4,549** |
| Gemma 3 4B |  **5,838** |  5,288 |      5,458 |
| Qwen3 8B   |      2,659 |  2,722 |  **2,788** |

Qwen3 8B ran without its drafter here, because both do not fit on the card with such a long text.

### Time to the first token

Milliseconds for a short question, median of 40. **Lower is better.**

| Model      |     KVLM |   Ollama | llama.cpp | Magnitude |
| ---------- | -------: | -------: | --------: | --------: |
| LFM3 1.7B  |  **8.3** |     18.0 |      24.1 |       8.6 |
| Qwen3 1.7B | **10.6** |     10.9 |      10.7 |         – |
| Gemma 3 1B |  **8.1** |     16.0 |      22.2 |         – |
| Qwen3 4B   |     19.6 | **16.8** |  **16.8** |         – |
| Gemma 3 4B | **18.8** |     31.1 |      43.6 |         – |
| Qwen3 8B   |     33.3 |     28.8 |  **28.7** |         – |

### How to read these numbers

- **Where the lead comes from.** Drafting and copying. Without either, all programs write at nearly the same speed, because the card's memory sets the limit: with Qwen3 8B 46 tokens per second in KVLM and 47 in the others. Treat differences below about 5% as a tie.
- **Where KVLM is behind.** Mainly in reading long prompts with Qwen3. [LIMITATIONS.md](LIMITATIONS.md) lists every such row.
- **Where drafting helps most.** In predictable text. On short maths and code questions Qwen3 8B reached 317 tokens per second with its drafter, on general ones 90.

<details>
<summary><b>Test setup, and programs that are not in the tables</b></summary>
<br>

- **Computer:** laptop with an NVIDIA RTX 4070 (8 GB, driver 621.47), Intel i7-14700HX, 32 GB of memory, Windows 11.
- **Programs:** Ollama 0.40.24, the llama.cpp server that comes with it (CUDA), Magnitude 0.3.53, Strata 0.1.94, neuralsplice 1.1.0.
- **Same conditions:** the same model files, always the likeliest token, and ten seconds of work before measuring. KVLM uses its default 8-bit cache. Windows' slowdown of background programs is switched off for all of them.
- **Runs:** the 40 questions once each, edits twice, long prompts three to five times. The run with the median time counts.
- **Replies differ** between programs, and new words cost far more than copied ones. Compare whole rows of the editing table and not single tasks.
- **Strata** runs large models only, none of the six above. It is made for cards with more memory than this one.
- **Magnitude** supports neither Qwen3 nor Gemma 3, and says that Muse Glimmer does not fit this laptop.
- **neuralsplice** was tested as its front door before llama.cpp without a drafter. On Windows that only passes requests on. Its fast part needs a specially built llama.cpp, which was not tested.
- **basalt** needs an RTX 50 card.
- **An earlier version of this page** said that its numbers for Ollama and llama.cpp were too low, because Windows had slowed those programs. Measured again without the slowdown, most came out about the same. The tables above are the new ones.

Run it yourself with [`bench/bench.py`](bench/bench.py), which also explains how to set up the other programs. [`bench/race.py`](bench/race.py) records the race.

</details>

## How it works

| Idea                         | In short                                                                                                                                                          |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Drafts by a helper model** | A small drafter proposes 15 tokens at once. The large model checks them in one pass and keeps what it agrees with. The text is exactly what it would write alone. |
| **Drafts by copying**        | When a reply repeats something from the conversation, the GPU finds the place and proposes what followed.                                                         |
| **Smaller cache**            | Keys and values in 16, 8 or 4 bits. The default of 8 bits halves the memory.                                                                                      |
| **Matrix units**             | On NVIDIA cards the products run on the tensor cores, through Vulkan.                                                                                             |
| **Never idle**               | Up to three steps are queued ahead, and the GPU itself decides which drafted tokens stay.                                                                         |
| **Fits your card**           | Kernels are timed on first use, and the fastest set is remembered.                                                                                                |

<details>
<summary><b>Drafting, in detail</b></summary>
<br>

A small drafter proposes 15 tokens at once. The large model checks them in a single pass and keeps the longest prefix it agrees with, plus one token of its own. With greedy decoding the text is exactly the text the large model writes alone. When a passage is hard to draft, KVLM measures that drafting does not pay and switches to plain decoding for a while.

When a reply repeats something already in the conversation, the best draft is the text itself. In every round the GPU searches the whole context for an earlier occurrence of the last 8 to 32 tokens. If there is one, KVLM proposes what followed it then and skips the drafter. The large model checks the copy like any other draft. Models without a drafter copy after 3 repeated tokens, and 32 tokens at a time while that works. When the reply departs from the old text for a word, KVLM goes on copying right behind that word. After a copy that turns out mostly wrong, only a match of 32 tokens is trusted until one works out again. The idea comes from [Strata](https://github.com/niko1221/strata); the search on the GPU is our own.

Speed on the RTX 4070 in tokens per second, best of three runs, replies of up to 500 tokens, one prompt per task. The text was identical in all eight.

| Task                                          | DFlash 2 only | With copies | Difference |
| --------------------------------------------- | ------------- | ----------- | ---------- |
| Rename a field in 3,000 characters of code    | 1,399         | 1,778       | +27%       |
| Correct the spelling of a text                | 1,063         | 1,310       | +23%       |
| Quote sentences from a text                   | 938           | 1,094       | +17%       |
| Summarise, JSON, new code, explanation, story | 264 to 679    | 264 to 671  | -2% to 0%  |

`kvlm-cli convert` turns published DFlash 2 and [DSpine](https://github.com/Tencent/DSpine) drafters into small GGUF files. KVLM picks the best path through a draft, and checks only as much of it as pays off.

Sampling with temperature, top-k, top-p and repetition penalty also runs on the GPU, so those steps can be queued like greedy ones. With the same seed, text with and without drafting is identical.

</details>

<details>
<summary><b>Kernels and matrix units, in detail</b></summary>
<br>

Activations are quantised to 8 bits in blocks that line up with the weight blocks, so matrix products use the GPU's packed dot product. Weights are interleaved over 32 rows. The attention kernel never stores a score matrix: it folds the softmax into its scan of the context, and up to 16 tokens share every key they read.

On NVIDIA cards KVLM multiplies matrices on the tensor cores through Vulkan's cooperative matrices. The weights are packed so that each of the 32 lanes of a subgroup reads just the elements it holds, and nothing passes through shared memory. A block of 256 prompt tokens now takes 18 to 37% less time than with the tile layout used before. Attention over the prompt uses matrix units that work across a whole workgroup. Other GPUs use the integer kernels. There it multiplies half floats into half floats, because GeForce cards are slow at such sums in 32 bits. After 4,096 tokens that took 26% off the attention step with Qwen3 4B.

The first time a model runs, KVLM times its kernels for a few seconds and remembers the fastest set for this card and driver in `.kvlm/kernels.json`.

</details>

<details>
<summary><b>Cache precision</b></summary>
<br>

Keys and values are stored in 16, 8 or 4 bits, with one scale per 32 values. The 4-bit format first applies a Walsh-Hadamard rotation, which spreads outliers so that 15 levels lose less. Follow-up messages reuse the cache instead of reading the conversation again.

Measured over 250 positions of one long English document, a small sample, against the 16-bit cache:

| Cache           | Memory for the test | Same most likely token | KL divergence |
| --------------- | ------------------- | ---------------------- | ------------- |
| 16-bit          | 94 MB               | 100%                   | 0             |
| 8-bit (default) | 50 MB               | 97.6%                  | 0.0014        |
| 4-bit           | 26 MB               | 93.6%                  | 0.021         |

</details>

<details>
<summary><b>Large and looped models</b></summary>
<br>

The first layers run on the processor and the rest on the card. Long prompts are read by the card alone, layer by layer. If a long text leaves no room for the drafter, KVLM unloads it and goes on without.

[LoopRes](https://github.com/ankit1063/LoopRes) models run their middle layers several times with the same weights. KVLM runs LoopRes Qwen3 1.7B at 92 tokens per second, against 157 for plain Qwen3 1.7B. Whether its answers are better was not measured.

</details>

<details>
<summary><b>Reading while you type</b></summary>
<br>

Paste a long text into the app and the model starts to read it at once, one block of 256 tokens at a time, while you write your question. Only the part that further typing cannot change is read. Sending the message interrupts it after the current block, and whatever was read stays in the cache. If you wait until it is done, the first token comes almost at once. Measured once per model on the RTX 4070 with about 3,500 tokens:

| Model      | First token, text read after sending | Text read while typing |
| ---------- | ------------------------------------ | ---------------------- |
| LFM3 1.7B  | 320 ms                               | 13 ms                  |
| Qwen3 4B   | 870 ms                               | 32 ms                  |
| Gemma 3 4B | 745 ms                               | 28 ms                  |

The total work is the same, and a little more if you delete the text again. Replies can differ in wording, because reading in different blocks rounds differently (`examples/ahead.rs`).

</details>

<details>
<summary><b>Long prompts on disk</b></summary>
<br>

After a reply to a prompt with 512 or more new tokens, KVLM writes the model's cache to
`.kvlm/prompts` in your home folder. A later prompt that starts with the same text loads it
instead of reading the text again, even after a restart. Measured on an RTX 4070 Laptop with a WD
SN560 NVMe drive, after a restart and with the file no longer in Windows' memory:

| Model      |       Prompt |  Read it | Same prompt from disk | Another short question about it |
| ---------- | -----------: | -------: | --------------------: | ------------------------------: |
| LFM3 1.7B  | 3,874 tokens |   379 ms |                 69 ms |                          107 ms |
| Qwen3 4B   | 3,791 tokens | 1,125 ms |                201 ms |                          218 ms |
| Gemma 3 4B | 4,190 tokens |   878 ms |                 98 ms |                          102 ms |

The times are to the first token, one run each. The reply is the same, token for token, as with the
cache still in memory (`examples/disk.rs`). A new text is not read any faster. Four threads read the file ahead of the GPU, which raised the speed on this drive from 2.5 to 3.5 GB/s.

**The files contain the text of your prompts, unencrypted.** They take up to 4 GB in all, and the
ones not used for longest are deleted first. Delete the folder to remove them. `--no-disk` turns
this off in the command line tool and the server; the app has no switch for it yet.

</details>

<details>
<summary><b>Memory between chats</b></summary>
<br>

After a reply, the model notes lasting facts that you state about yourself, such as your home or diet. When a new question fits one, KVLM puts it behind the question. Questions that fit nothing stay unchanged. The facts are in `.kvlm/memory.json`, unencrypted, at most 128 KB. The app shows them, deletes them and can switch the memory off. The idea comes from [MemKernel](https://github.com/flufy3d/MemKernel).

</details>

## Puzzles, solved exactly

Small language models are poor at puzzles. KVLM includes eleven tiny networks from [LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP) that solve mazes, Sudokus, Tower of Hanoi and more. Type or paste a puzzle into the chat and the matching network answers. Ordinary code checks every answer before you see it.

<details>
<summary><b>All puzzles and how to write them</b></summary>
<br>

Small language models are poor at puzzles. In a quick trial LFM3 1.7B got 3 of 5 parities of 24 bits right, 3 of 5 shortest paths in graphs of 12 nodes, and failed the one Sudoku it was given.

KVLM therefore includes eleven transformers from [LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP), a research project in which the weights were written by hand instead of trained. Each is a single block that loops until the puzzle is solved. Type or paste one of these puzzles into the chat and the matching network answers:

| Puzzle                                  | What to write                                                             |
| --------------------------------------- | ------------------------------------------------------------------------- |
| Maze, up to 128 x 128                   | Rows of `#` for walls, spaces or dots for open cells, one `S` and one `G` |
| Sudoku                                  | Nine rows, or 81 characters in one line, with `0` or `.` for empty cells  |
| Tower of Hanoi, up to 20 disks          | `Solve the Tower of Hanoi with 4 disks`                                   |
| Checker jumping, up to 40 per side      | `Solve checker jumping with 3 checkers`                                   |
| Parity                                  | `What is the parity of 0110101?`                                          |
| Shortest path in a graph, nodes 0 to 63 | `0>1 1>2 2>3 5>0 ? 0 3`                                                   |
| Chain of assignments                    | `x3 = 7; x5 = x3 + 4; ? x5`                                               |
| Boolean expression                      | `not (True and False) or False`                                           |
| Closing brackets                        | `Close the brackets: [ { (`                                               |

Ordinary code checks every answer before you see it. If the check fails, the language model replies instead. The networks run on the CPU and need no extra download. Twelve random Sudokus with 28 givens took under 0.1 seconds each and a hard one from the project 0.6, a random 30 x 30 maze 0.06, and 16 disks of Hanoi (65,535 moves) 0.24. Sudokus that need much more searching can take far longer; press **Stop** to give up.

Two more networks, `web_of_lies` and `shuffled_objects`, only understand the exact wording of their benchmark, so they are on the command line and not in the chat.

These networks do not make the language model faster. The Rust version gave the same output as the project's own Python runner on all 173 random inputs tried, across ten of the networks. The eleventh, Sudoku, was not compared that way, but solved its example and twelve random puzzles.

</details>

## Command line

`kvlm-cli` is the engine without the window.

| Command                                               | What it does                          |
| ----------------------------------------------------- | ------------------------------------- |
| `kvlm-cli download`                                   | Get the default model                 |
| `kvlm-cli run "Explain what a hash map is"`           | Answer one question                   |
| `kvlm-cli run --model qwen3:4b "Name three rivers"`   | The same with another model           |
| `kvlm-cli run --kv q4 --draft off --no-think "Hello"` | 4-bit cache, no drafting, no thinking |
| `kvlm-cli models`                                     | List the models it can run            |
| `kvlm-cli devices`                                    | List the graphics cards               |
| `kvlm-cli solve maze.txt`                             | Solve a puzzle                        |
| `kvlm-cli bench bench/short.txt`                      | Measure speed                         |
| `kvlm-cli serve`                                      | Start the server for other programs   |

### Use KVLM in place of Ollama

`kvlm-cli serve` speaks [Ollama's API](https://github.com/ollama/ollama/blob/main/docs/api.md) on Ollama's port, so programs made for Ollama can use KVLM without changes. The address is `http://127.0.0.1:11434` and the model is `lfm3:1.7b`. If Ollama is running and has that port, KVLM takes 11435 and says so; `--port` picks another.

```
curl http://127.0.0.1:11434/api/chat -d "{\"model\": \"lfm3:1.7b\", \"messages\": [{\"role\": \"user\", \"content\": \"Name three rivers\"}]}"
```

Even the `ollama` program works with it: `ollama run lfm3:1.7b`, `list`, `ps` and `show`. If KVLM is on 11435, set `OLLAMA_HOST=127.0.0.1:11435` first.

| Address                                                              | What it does                                                                            |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `POST /api/chat`, `POST /api/generate`                               | Write text, streamed or whole, with thinking and timings. `/api/chat` also calls tools. |
| `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `GET /api/version` | Describe the model and the server                                                       |
| `POST /api/pull`                                                     | Succeeds for `lfm3:1.7b`, which is already there                                        |
| `POST /v1/chat/completions`, `GET /v1/models`                        | The OpenAI API, as Ollama offers it. Any key works.                                     |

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

| Folder             | Contents                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------ |
| `crates/kvlm-core` | The engine: GGUF reader, tokenizer, WGSL kernels, cache, sampling, DFlash 2 loop, model download |
| `crates/kvlm-app`  | The desktop app, built with [Rune](https://github.com/anomalyco/rune)                            |
| `crates/kvlm-cli`  | The command line tool                                                                            |
| `bench`            | The benchmark script and its prompts                                                             |

`examples/memlab` shows what a model would remember. Other developer tools check the engine. `gpucheck` compares the GPU's logits with a plain CPU implementation and times every kernel. `lookup` measures what copied drafts gain. `selftest` checks that speculative and plain decoding agree, that follow-up messages reuse the cache correctly, and how much each cache format loses.

## What was tested

|                                | Windows, NVIDIA RTX 4070                        | Windows, Intel UHD                      |
| ------------------------------ | ----------------------------------------------- | --------------------------------------- |
| App opens and answers          | Yes                                             | Not tested                              |
| Engine writes correct text     | Yes                                             | Yes                                     |
| Drafted text equals plain text | 56 of 56 replies, two models, all cache formats | 1 of 1 reply                            |
| Speed measured                 | Yes                                             | 41 tokens per second in one short reply |
| Local server                   | Yes                                             | Not tested                              |

<details>
<summary><b>Tokenizer and server</b></summary>
<br>

The tokenizer agrees with llama.cpp on 841 of 842 test texts. The one difference is on purpose: a `<think>` typed by the user stays plain text. AMD GPUs have not been tested.

The server was tested with the `ollama` program 0.40.24 and the Python libraries `ollama` 0.4.7 and `openai` 1.68.2. In ten requests that offered two tools, eight of which needed one, the model chose correctly every time. The prompts match the model's own chat template exactly in the 14 variants compared.

</details>

[LIMITATIONS.md](LIMITATIONS.md) says where KVLM is slower than others, what is missing and what was never tested.

## Credits

<details>
<summary><b>Projects, papers and models that KVLM builds on</b></summary>
<br>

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
- [basalt](https://github.com/jesdga95/basalt) (MIT), for ideas on copied drafts.

</details>

KVLM's own code is under the [MIT License](LICENSE). The weights of LFM3 1.7B are under the LFM Open License v1.0, which limits commercial use by larger companies.
