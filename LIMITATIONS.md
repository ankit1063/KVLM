# Where KVLM is lacking

Everything here was measured or checked on 26 December 2026, on one laptop with an NVIDIA RTX 4070 (8 GB) and Windows 11. The numbers behind it are in the [README](README.md#benchmarks).

## Slower than Ollama or llama.cpp

| What                                                       |            KVLM | Best of the others |
| ---------------------------------------------------------- | --------------: | -----------------: |
| LFM3 1.7B, writing without drafting                        |    197 tokens/s |    207 (Magnitude) |
| Qwen3 1.7B, writing without drafting                       |    163 tokens/s |       166 (Ollama) |
| Qwen3 4B, writing without drafting                         |     79 tokens/s |        82 (Ollama) |
| Qwen3 8B, writing without drafting                         |     46 tokens/s |        47 (Ollama) |
| Gemma 3 1B, writing after prompts of 800 to 2,600 tokens   |    200 tokens/s |    210 (llama.cpp) |
| Gemma 3 1B, writing after a prompt of 6,200 tokens or more |    191 tokens/s |       212 (Ollama) |
| Qwen3 4B, writing after a prompt of 6,200 tokens or more   |     50 tokens/s |        66 (Ollama) |
| Qwen3 8B, writing after a prompt of 6,200 tokens or more   |     35 tokens/s |        41 (Ollama) |
| Qwen3 1.7B, reading prompts of 800 to 2,600 tokens         | 12,538 tokens/s | 13,638 (llama.cpp) |
| Qwen3 4B, reading prompts of 800 to 2,600 tokens           |  4,824 tokens/s |  5,294 (llama.cpp) |
| Qwen3 8B, reading prompts of 800 to 2,600 tokens           |  2,811 tokens/s |  3,007 (llama.cpp) |
| Qwen3 1.7B, reading a prompt of 6,200 tokens or more       | 10,507 tokens/s | 11,571 (llama.cpp) |
| Gemma 3 1B, reading a prompt of 6,200 tokens or more       | 17,395 tokens/s | 17,910 (llama.cpp) |
| Qwen3 4B, reading a prompt of 6,200 tokens or more         |  4,221 tokens/s |  4,549 (llama.cpp) |
| Qwen3 8B, reading a prompt of 6,200 tokens or more         |  2,659 tokens/s |  2,788 (llama.cpp) |
| Qwen3 4B, first token                                      |         19.6 ms |      16.8 (Ollama) |
| Qwen3 8B, first token                                      |         33.3 ms |   28.7 (llama.cpp) |

- Reading a prompt of 60,000 tokens with LFM3 was slower than in llama.cpp (7,372 against 8,852 tokens per second). That was before the current matrix kernel, and has not been measured again.
- With drafting, KVLM uses more graphics memory than the others for Qwen3 4B and 8B, because the drafter is loaded too.
- With a drafter, a copied guess is at most 16 tokens long. Without one it is 32.

## Missing

- **Models:** no support for Dory 2 or Loyal, for images or for sound. Mixture-of-experts models cannot spread their experts over graphics memory, main memory and disk.
- **CUDA:** KVLM only uses Vulkan on Windows and Metal on a Mac.
- **Drafters:** Qwen3 1.7B, Gemma 3 and LoopRes have none here, so on ordinary questions they write no faster than plain decoding.
- **Server:** one model and one reply at a time. No enforced JSON, embeddings or images. It is part of the command line tool, not of the app.
- **App:** chats are not saved when you close it. It cannot call tools, and has no switch for the prompts it keeps on disk.
- **Downloads:** not signed, so Windows and macOS warn on first start.

## Weaker quality

- The 4-bit cache is not for every model. With Qwen3 1.7B it loses much (KL divergence 0.37). Keep the default 8 bits.
- When a text does not fit in graphics memory with the 8-bit cache, KVLM switches to 8-bit keys with 4-bit values, which is a little less accurate. If that is still not enough, it unloads the drafter and writes more slowly. On 8 GB this can happen to Qwen3 8B with a prompt of about 6,000 tokens or more.
- Skipping the unimportant parts of a long prompt found 5 or 6 of 10 facts where full reading found 8. It is only an experiment in the developer tools.
- The memory between chats was tested with LFM3 on 20 made-up messages and 22 questions. Smaller or other models may note wrong or useless facts. Its rules only know English.

## Not tested

- **Mac:** the app is built automatically but was never run on a real Mac.
- **AMD graphics cards**, and Intel cards beyond one short check on an integrated one.
- **Llama and Mistral files:** the code exists, but was never run on a real model.
- **LoopRes:** its numbers match a separate calculation, but whether its answers are better than those of plain Qwen3 1.7B is unknown.
- **Prompts longer than about 60,000 tokens.**
- **basalt** needs an RTX 50 card and does not run on this laptop. **Strata** was only compared with Muse Glimmer, and Magnitude only with LFM3 1.7B, because they do not run the other models here.

## About the measurements

One laptop, one day, and mostly one run per question. Speeds change with temperature, driver and what else is running. Differences below about 5% should be read as a tie.
