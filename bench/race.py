"""Record KVLM, llama.cpp and Ollama answering the same prompt, and draw them side by side as a GIF.

    kvlm-cli serve --port 11500
    python bench/race.py record chat race.json         chat, qwen1.7b, qwen4b or gemma4b;
                                                       LLAMA_SERVER is the path of llama-server
    python bench/race.py draw race.json race.gif       needs Pillow and ffmpeg

The engines are asked through their streaming APIs, one after the other, so that each has the
GPU to itself, and all of them at full speed: Windows slows background programs otherwise. Each answers a long warm-up question first, then the prompt RUNS times with
another question in between, and the run with the median time is shown. The replay keeps the
time at which every piece of text arrived. The tokens per second at the end are the engine's
own figure; until then they are estimated from the share of the text that has arrived.
"""

import json, subprocess, sys, time, urllib.request
from pathlib import Path

import bench
from bench import LFM, full_speed, llama_server, own_ollama

HERE = Path(__file__).parent
KVLM = "http://127.0.0.1:11500"
RUNS = 3


def first_prompt(file):
    return (HERE / file).read_text(encoding="utf8").splitlines()[0].replace("\\n", "\n")


def engines(model, ollama=None, options=None, notes=("drafts copied from earlier text", "its normal settings", "its normal settings")):
    return [dict(name="KVLM", note=notes[0], url=KVLM, model=model, options={}),
            dict(name="llama.cpp", note=notes[1], model=model),
            dict(name="Ollama", note=notes[2], model=ollama or model, options=options or {})]


# Always the first prompt of a benchmark set, whichever engine it suits.
# Copied drafts help KVLM most when text is edited, so only one of the races is an edit.
LAPTOP = ", 4 bits, on a laptop RTX 4070"
RACES = {
    "chat": dict(title="LFM3 1.7B" + LAPTOP, prompt=first_prompt("short.txt"),
                 engines=engines(LFM, "kvlm-lfm3-q4-draft", dict(draft_num_predict=15),
                                 ("DFlash 2 drafts, 8-bit cache", "DFlash 2 drafts of 15 tokens", "DFlash 2 drafts of 15 tokens"))),
    "qwen1.7b": dict(title="Qwen3 1.7B" + LAPTOP, prompt=first_prompt("short.txt"), engines=engines("qwen3:1.7b")),
    "qwen4b": dict(title="Qwen3 4B" + LAPTOP, prompt=first_prompt("edits.txt"),
                   engines=engines("qwen3:4b", notes=("DFlash 2 drafts and copied text", "its normal settings, no drafter", "its normal settings, no drafter"))),
    "gemma4b": dict(title="Gemma 3 4B" + LAPTOP, prompt=first_prompt("short.txt"), engines=engines("gemma3:4b")),
}


def stream(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=300)


def ask(engine, prompt, most):
    """The pieces of the reply with the time at which each arrived, without Qwen's thinking."""
    messages, thinks = [dict(role="user", content=prompt)], not engine["model"].startswith("qwen3")
    pieces, start = [], time.perf_counter()

    def keep(kind, text):
        if text:
            pieces.append([round(time.perf_counter() - start, 4), kind, text])

    if engine["name"] == "llama.cpp":
        body = dict(messages=messages, temperature=0, max_tokens=most, stream=True, chat_template_kwargs=dict(enable_thinking=thinks))
        for line in stream(engine["url"] + "/v1/chat/completions", body):
            if not line.startswith(b"data: {"):
                continue
            r = json.loads(line[6:])
            for choice in r.get("choices", []):
                keep("thinking", choice["delta"].get("reasoning_content"))
                keep("content", choice["delta"].get("content"))
            t = r.get("timings") or {}
            if t:
                tokens, seconds = t["predicted_n"], t["predicted_ms"] / 1e3
    else:
        options = dict(temperature=0, repeat_penalty=1.0, num_ctx=8192, num_predict=most) | engine["options"]
        body = dict(model=engine["model"], messages=messages, options=options) | ({} if thinks else dict(think=False))
        for line in stream(engine["url"] + "/api/chat", body):
            r = json.loads(line)
            for kind in ("thinking", "content"):
                keep(kind, r.get("message", {}).get(kind))
        tokens, seconds = r["eval_count"], r["eval_duration"] / 1e9
    return dict(pieces=pieces, tokens=tokens, speed=tokens / seconds)


def run(e, prompt):
    """The run with the median time, after a warm-up."""
    ask(e, "Write a long story about a sailor.", 1200)
    runs = []
    for _ in range(RUNS):
        ask(e, "Count from one to twenty.", 60)
        runs.append(ask(e, prompt, 2000))
    return sorted(runs, key=lambda r: r["pieces"][-1][0])[RUNS // 2]


def record(race):
    with own_ollama():
        for e in race["engines"]:
            if e["name"] == "llama.cpp":
                with llama_server(e["model"], False) as e["url"]:
                    e |= run(e, race["prompt"])
            else:
                if e["name"] == "Ollama":
                    # Its settings decide which program it starts, so load it with those of the race.
                    e["url"] = bench.OLLAMA.removesuffix("/api/")
                    ask(e, "Hello", 1)
                    full_speed(bench.OLLAMA_PID)
                e |= run(e, race["prompt"])
                stream(e["url"] + "/api/generate", dict(model=e["model"], keep_alive=0)).read()
            print(f"{e['name']}: {e['tokens']} tokens in {e['pieces'][-1][0]:.2f} s, {e['speed']:.0f} tokens/s")
    return race


# ---- drawing -------------------------------------------------------------------------------

W, H, FPS, HOLD = 1200, 640, 15, 4.0
PAGE, CARD, LINE = "#0f131c", "#171c28", "#2a3142"
BRIGHT, DIM, BLUE, AMBER = "#e8ebf2", "#8a93a6", "#8fa2ff", "#f0b04a"


def draw(race, out):
    from PIL import Image, ImageDraw, ImageFont

    fonts = Path("C:/Windows/Fonts")
    font = lambda name, size: ImageFont.truetype(str(fonts / name), size)
    title, head, big, small, mono = (font("segoeui.ttf", 17), font("segoeuib.ttf", 24), font("segoeuib.ttf", 40),
                                     font("segoeui.ttf", 15), font("consola.ttf", 14))
    clock = font("consola.ttf", 34)
    engines = race["engines"]
    gap, top, bottom = 20, 118, H - 48
    width = (W - 2 * 40 - gap * (len(engines) - 1)) // len(engines)
    columns = int((width - 40) // mono.getlength("0"))
    rows = (bottom - top - 118) // 18

    def lines_at(e, t):
        """The text so far as lines of (kind, text), wrapped."""
        lines = [["", ""]]
        for at, kind, text in e["pieces"]:
            if at > t:
                break
            for ch in text:
                if ch == "\n" or len(lines[-1][1]) >= columns:
                    lines.append([kind, ""])
                if ch != "\n":
                    lines[-1] = [kind, lines[-1][1] + ch]
        return lines

    total = [sum(len(p[2]) for p in e["pieces"]) for e in engines]
    last = max(e["pieces"][-1][0] for e in engines)
    prompt = " ".join(race["prompt"].split())
    while title.getlength(prompt) > W - 300:
        prompt = prompt[:-8].rstrip() + " …"

    def frame(t):
        im = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(im)
        d.text((40, 30), race["title"], font=head, fill=BRIGHT)
        d.text((40, 70), prompt, font=title, fill=DIM)
        d.text((W - 40, 34), f"{min(t, last):.1f} s", font=clock, fill=BRIGHT, anchor="ra")
        for i, e in enumerate(engines):
            x, end = 40 + i * (width + gap), e["pieces"][-1][0]
            color = BLUE if i == 0 else BRIGHT
            d.rounded_rectangle((x, top, x + width, bottom), 12, fill=CARD, outline=BLUE if i == 0 else LINE)
            d.text((x + 20, top + 14), e["name"], font=head, fill=color)
            d.text((x + 20, top + 48), e["note"], font=small, fill=DIM)
            first = e["pieces"][0][0]
            here = sum(len(p[2]) for p in e["pieces"] if p[0] <= t)
            count = round(e["tokens"] * here / total[i])
            done = t >= end
            # The first moments are too short for a steady figure.
            speed = e["speed"] if done else count / (t - first) if t > first + 0.15 else None
            d.text((x + width - 78, top + 6), f"{speed:.0f}" if speed else "–", font=big, fill=color, anchor="ra")
            d.text((x + width - 20, top + 30), "tok/s", font=small, fill=DIM, anchor="ra")
            state, dot = ("reading the prompt", AMBER) if t < first else (f"finished after {end:.1f} s", DIM) if done else ("writing", BLUE)
            d.line((x, top + 78, x + width, top + 78), fill=LINE)
            d.ellipse((x + 20, top + 89, x + 28, top + 97), fill=dot)
            d.text((x + 36, top + 82), state, font=small, fill=DIM)
            d.text((x + width - 20, top + 82), f"{count} tokens", font=small, fill=DIM, anchor="ra")
            for n, (kind, line) in enumerate(lines_at(e, t)[-rows:]):
                d.text((x + 20, top + 112 + n * 18), line, font=mono, fill=DIM if kind == "thinking" else BRIGHT)
        note = "Each engine ran alone on the same laptop, with the same model file and greedy decoding. Replayed side by side in real time."
        d.text((W // 2, H - 32), note, font=small, fill=DIM, anchor="ma")
        return im

    graph = "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-vf", graph, "-loop", "0", out], stdin=subprocess.PIPE)
    count = int((last + HOLD) * FPS) + 1
    for n in range(count):
        pipe.stdin.write(frame(n / FPS).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        sys.exit("ffmpeg failed")
    frame(last).save(Path(out).with_suffix(".png"))
    print(f"{out}: {count} frames, {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "record" and sys.argv[2] in RACES:
        Path(sys.argv[3]).write_text(json.dumps(record(RACES[sys.argv[2]])), encoding="utf8")
    elif len(sys.argv) == 4 and sys.argv[1] == "draw":
        draw(json.loads(Path(sys.argv[2]).read_text(encoding="utf8")), sys.argv[3])
    else:
        sys.exit(__doc__)
