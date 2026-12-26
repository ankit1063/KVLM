# Where KVLM is lacking

Everything here was measured or checked on 26 December 2026, on one laptop with an NVIDIA RTX 4070 (8 GB) and Windows 11. The numbers behind it are in the [README](README.md#benchmarks).

## Slower than Ollama or llama.cpp

| What | KVLM | Best of the others |
|---|---:|---:|
| Gemma 3 1B, writing after a prompt of 2,100 to 2,500 tokens | 170 tokens/s | 209 (Ollama) |
| Qwen3 4B, writing without guessing | 78 tokens/s | 83 (Ollama) |
| Qwen3 8B, writing without guessing | 46 tokens/s | 47 (llama.cpp) |
| Gemma 3 4B, writing after a long prompt | 74 tokens/s | 79 (llama.cpp) |
| Qwen3 1.7B, reading long prompts | 12,439 tokens/s | 13,582 (llama.cpp) |
| Qwen3 4B, reading long prompts | 5,158 tokens/s | 5,514 (llama.cpp) |
| Qwen3 8B, reading long prompts | 2,871 tokens/s | 2,994 (llama.cpp) |

- Reading a prompt of 60,000 tokens with LFM3 was slower than in llama.cpp (7,372 against 8,852 tokens per second). That was before the current matrix kernel, and has not been measured again.
- With guessing, KVLM uses more graphics memory than the others for Qwen3 4B and 8B, because the drafter is loaded too.
- A copied guess is at most 16 tokens long. Longer ones could speed up edits of long texts.

## Missing

- **Models:** no support for Dory 2 or Loyal, for images or for sound. Mixture-of-experts models cannot spread their experts over graphics memory, main memory and disk.
- **CUDA:** KVLM only uses Vulkan on Windows and Metal on a Mac.
- **Drafters:** Qwen3 1.7B, Gemma 3 and LoopRes have none here, so on ordinary questions they write no faster than plain decoding.
- **Server:** one model and one reply at a time. No enforced JSON, embeddings or images. It is part of the command line tool, not of the app.
- **App:** chats are not saved when you close it. It cannot call tools, and has no switch for the prompts it keeps on disk.
- **Downloads:** not signed, so Windows and macOS warn on first start.

## Weaker quality

- The 4-bit cache is not for every model. With Qwen3 1.7B it loses much (KL divergence 0.37). Keep the default 8 bits.
- When a text does not fit in graphics memory with the 8-bit cache, KVLM switches to 8-bit keys with 4-bit values, which is a little less accurate.
- Skipping the unimportant parts of a long prompt found 5 or 6 of 10 facts where full reading found 8. It is only an experiment in the developer tools.
- The memory between chats was tested with LFM3 on 20 made-up messages and 22 questions. Smaller or other models may note wrong or useless facts. Its rules only know English.

## Not tested

- **Mac:** the app is built automatically but was never run on a real Mac.
- **AMD graphics cards**, and Intel cards beyond one short check on an integrated one.
- **Llama and Mistral files:** the code exists, but was never run on a real model.
- **LoopRes:** its numbers match a separate calculation, but whether its answers are better than those of plain Qwen3 1.7B is unknown.
- **Prompts longer than about 60,000 tokens.**
- **Strata and Magnitude** are not compared yet. **basalt** needs an RTX 50 card and does not run on this laptop.

## About the measurements

One laptop, one day, and mostly one run per question. Speeds change with temperature, driver and what else is running. Differences below about 5% should be read as a tie.
