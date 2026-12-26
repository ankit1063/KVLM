"""Compare KVLM with Ollama and llama.cpp on the same model files, prompts and GPU.

    python bench/bench.py [<model> ...] [--engines kvlm ollama] [--sets short long edits chat]
                          [--runs 3] [--max 384] [--json out.json]

Models are names that both programs know, such as qwen3:4b; `kvlm-cli models` lists them. LFM3 has
to be given to Ollama first, once alone and once with its drafter:

    ollama create kvlm-lfm3-q4 -f Modelfile         FROM <LFM3-1.7B-QAD-Q4_0.gguf>
    ollama create kvlm-lfm3-q4-draft -f Modelfile   the same, plus DRAFT <LFM3-1.7B-DFlash2-Q4_0.gguf>

Engines: kvlm          its normal settings
         kvlm-plain    without drafting
         ollama        its normal settings; for LFM3 with the drafter and 15 tokens a draft,
                       which is faster than the 4 it uses by default
         ollama-plain  without a drafter
         llama.cpp     its own server, LLAMA_SERVER, here the one that Ollama ships. All layers on
                       the GPU, flash attention, and for LFM3 the drafter with 15 tokens
         llama.cpp-plain  without a drafter
         llama.cpp-ngram  guesses what followed the last three tokens earlier in the text
         magnitude     a `magnitude serve` that is running already, MAGNITUDE its address, with
                       the model file in one of its folders. LFM3 only: it cannot use this drafter,
                       and has no Qwen3 or Gemma 3
         neuralsplice  llama.cpp-plain behind the front door of neuralsplice, SPLICE_DOOR

Greedy decoding, one engine at a time, each prompt from an empty cache. Every program first
works for ten seconds, so that the GPU and its driver settle. Every prompt runs --runs
times and the run with the median time counts, so use an odd number. Speeds are total tokens
over total seconds of a set, as each engine reports them. "memory" is what nvidia-smi shows at most.
"""

import ctypes, argparse, contextlib, json, os, subprocess, tempfile, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
CLI = os.environ.get("KVLM_CLI", "kvlm-cli")
OLLAMA = "http://127.0.0.1:11434/api/"
LFM = "lfm3:1.7b"


def kvlm(model, plain, file, runs, most):
    think = [] if model == LFM else ["--no-think"]
    command = [CLI, "bench", str(file), "--model", model, *think, "--draft", "off" if plain else "adaptive",
               "--runs", str(runs), "--max", str(most)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"KVLM stopped: {done.stderr.strip()[-2000:]}")
    out = done.stdout
    rows = [line.split("\t") for line in out.splitlines()[1:]]
    return [(int(r[0]), int(r[2]), float(r[3]), int(r[4]), float(r[5])) for r in rows]


def post(path, body):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=300))


def warm_up(ask):
    """At least ten seconds of work, as much as KVLM does before it is measured."""
    start = time.time()
    n = 0
    while time.time() < start + 10:
        n += 1
        ask(f"Count from {n} to {n + 200}.", 200)


def ollama(model, plain, file, runs, most):
    options = dict(temperature=0, repeat_penalty=1.0, num_ctx=8192)
    body = dict(stream=False, model=model, options=options)
    if model == LFM:
        body["model"] = "kvlm-lfm3-q4" + ("" if plain else "-draft")
        options |= {} if plain else dict(draft_num_predict=15)
    elif "thinking" in post("show", dict(model=model)).get("capabilities", []):
        body["think"] = False

    def ask(text, most=most):
        return post("chat", body | dict(messages=[dict(role="user", content=text)], options=options | dict(num_predict=most)))

    ask("Hello", 1)
    full_speed(OLLAMA_PID)
    warm_up(ask)
    rows = []
    for i, prompt in enumerate(p for p in file.read_text(encoding="utf8").splitlines() if p.strip()):
        for run in range(runs):
            r = ask(prompt.replace("\\n", "\n"))
            # Ollama serves a repeated prompt from its cache, so only the first run counts for reading.
            read = rows[-1][2] if run else r["prompt_eval_duration"] / 1e9
            rows.append((i, r["prompt_eval_count"], read, r["eval_count"], r["eval_duration"] / 1e9))
    post("generate", dict(model=body["model"], keep_alive=0))
    return rows


def full_speed(program):
    """Windows slows programs in the background down. KVLM switches that off for itself, so do
    the same for the others, given by process id or name, and for the programs that they start."""
    if os.name != "nt" or os.environ.get("SLOWED"):
        return
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p

    class Entry(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("usage", ctypes.c_ulong), ("pid", ctypes.c_ulong), ("heap", ctypes.c_size_t),
                    ("module", ctypes.c_ulong), ("threads", ctypes.c_ulong), ("parent", ctypes.c_ulong), ("priority", ctypes.c_long),
                    ("flags", ctypes.c_ulong), ("name", ctypes.c_char * 260)]

    parents, names, entry = {}, {}, Entry(size=ctypes.sizeof(Entry))
    snapshot = ctypes.c_void_p(kernel.CreateToolhelp32Snapshot(2, 0))
    more = kernel.Process32First(snapshot, ctypes.byref(entry))
    while more:
        parents[entry.pid], names[entry.pid] = entry.parent, entry.name.decode(errors="replace")
        more = kernel.Process32Next(snapshot, ctypes.byref(entry))
    kernel.CloseHandle(snapshot)
    family = {program} if isinstance(program, int) else {pid for pid, name in names.items() if name == program}
    while new := {child for child, parent in parents.items() if parent in family} - family:
        family |= new
    state = (ctypes.c_ulong * 3)(1, 1 | 4, 0)
    for one in family:
        handle = ctypes.c_void_p(kernel.OpenProcess(0x200, False, one))
        kernel.SetProcessInformation(handle, 4, state, 12)
        kernel.CloseHandle(handle)


@contextlib.contextmanager
def own_ollama():
    """A second Ollama beside the user's, on a port of its own and with the same models."""
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11602", OLLAMA_NOPRUNE="1")
    process = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    global OLLAMA, OLLAMA_PID
    OLLAMA, OLLAMA_PID = "http://127.0.0.1:11602/api/", process.pid
    try:
        for _ in range(120):
            with contextlib.suppress(OSError):
                urllib.request.urlopen(OLLAMA + "version", timeout=1)
                break
            time.sleep(0.25)
        yield
    finally:
        process.terminate()
        process.wait()


@contextlib.contextmanager
def llama_server(model, plain, extra=()):
    """llama-server on the model file that Ollama uses. Gives the address to ask."""
    def path(name, key="FROM"):
        lines = post("show", dict(model=name))["modelfile"].splitlines()
        return next(line.split(" ", 1)[1].strip().strip('"') for line in lines if line.startswith(key + " "))

    ours = model == LFM
    server = Path(os.environ["LLAMA_SERVER"])
    command = [server, "-m", path("kvlm-lfm3-q4-draft" if ours else model), "--port", "11600", "--host", "127.0.0.1",
               "-ngl", "999", "-c", "8192", "-np", "1", "-fa", "on", "--jinja", *extra]
    if ours and not plain:
        command += ["-md", path("kvlm-lfm3-q4-draft", "DRAFT"), "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
                    "--spec-draft-ngl", "999"]
    # The CUDA library that comes with Ollama lies in a folder of its own.
    cuda = server.parent / "cuda_v13"
    env = dict(os.environ)
    if cuda.exists():
        env |= dict(PATH=f"{cuda};{server.parent};{env['PATH']}", GGML_BACKEND_PATH=str(cuda / "ggml-cuda.dll"))
    process = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    full_speed(process.pid)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen("http://127.0.0.1:11600/health", timeout=1)
                break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError(f"{server.name} did not start")
                time.sleep(0.25)
        yield "http://127.0.0.1:11600"
    finally:
        process.terminate()
        process.wait()


@contextlib.contextmanager
def splice_door(url):
    """The front door of neuralsplice before llama-server. On Windows it only passes requests on. Its own
    drafting needs a llama.cpp built with its patches."""
    with tempfile.TemporaryDirectory() as folder:
        route = Path(folder) / "route.json"
        route.write_text(json.dumps(dict(engines=dict(only=dict(url=url, model="only")))))
        door = subprocess.Popen([os.environ["SPLICE_DOOR"], route, "127.0.0.1", "11601"], cwd=folder,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(2)
            yield "http://127.0.0.1:11601"
        finally:
            door.terminate()
            door.wait()


def llama_ngram(model, plain, file, runs, most):
    size = ["--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "16"]
    return llama(model, True, file, runs, most, ["--spec-type", "ngram-simple", *size])


def neuralsplice(model, plain, file, runs, most):
    return llama(model, True, file, runs, most, splice=True)


def llama(model, plain, file, runs, most, extra=(), splice=False):
    with llama_server(model, plain, extra) as server, (splice_door if splice else contextlib.nullcontext)(server) as url:
        def ask(text, most=most):
            body = dict(model="only", messages=[dict(role="user", content=text)], temperature=0, max_tokens=most, cache_prompt=False,
                        chat_template_kwargs=dict(enable_thinking=model == LFM))
            request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            start = time.perf_counter()
            timings = json.load(urllib.request.urlopen(request, timeout=300))["timings"]
            if splice:
                # The server cannot see what the door costs.
                timings["predicted_ms"] = (time.perf_counter() - start) * 1e3 - timings["prompt_ms"]
            return timings

        warm_up(ask)
        rows = []
        for i, prompt in enumerate(p for p in file.read_text(encoding="utf8").splitlines() if p.strip()):
            for _ in range(runs):
                t = ask(prompt.replace("\\n", "\n"))
                rows.append((i, t["prompt_n"], t["prompt_ms"] / 1e3, t["predicted_n"], t["predicted_ms"] / 1e3))
        return rows


def magnitude(model, plain, file, runs, most):
    url = os.environ.get("MAGNITUDE", "http://127.0.0.1:10111") + "/inference/v1/"
    listed = json.load(urllib.request.urlopen(url + "models", timeout=10))["data"]
    name = next(m["id"] for m in listed if model == LFM and "lfm3" in m["id"])

    def ask(text, most=most):
        body = dict(model=name, messages=[dict(role="user", content=text)], temperature=0, max_tokens=most, cache_prompt=False)
        request = urllib.request.Request(url + "chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(request, timeout=300))["timings"]

    ask("Hello", 1)
    full_speed("magnitude-service.exe")
    warm_up(ask)
    rows = []
    for i, prompt in enumerate(p for p in file.read_text(encoding="utf8").splitlines() if p.strip()):
        for run in range(runs):
            t = ask(prompt.replace("\\n", "\n"))
            # As with Ollama, only the first run reads the whole prompt.
            whole = (t["cache_n"] + t["prompt_n"], rows[-1][2] if run else t["prompt_ms"] / 1e3)
            rows.append((i, *whole, t["predicted_n"], t["predicted_ms"] / 1e3))
    return rows


def median(rows, seconds):
    """The run with the median time, for every prompt."""
    for i in sorted({r[0] for r in rows}):
        mine = sorted((r for r in rows if r[0] == i), key=lambda r: r[seconds])
        yield mine[len(mine) // 2]


def speed(rows, tokens, seconds):
    runs = list(median(rows, seconds))
    return sum(r[tokens] for r in runs) / sum(r[seconds] for r in runs)


class Memory(threading.Thread):
    """The most GPU memory in use while `with` runs, in MB."""

    def __enter__(self):
        self.most, self.over = 0, threading.Event()
        self.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.join()

    def run(self):
        ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        while not self.over.wait(2):
            try:
                self.most = max(self.most, int(subprocess.run(ask, capture_output=True, text=True).stdout.split()[0]))
            except (OSError, ValueError, IndexError):
                return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=[LFM])
    ap.add_argument("--engines", nargs="+", default=["kvlm", "ollama"])
    ap.add_argument("--sets", nargs="+", default=["short", "long", "edits"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max", type=int, default=384)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    results = {}
    with own_ollama():
        for model in a.models:
            for name in a.sets:
                for engine in a.engines:
                    other = {"llama.cpp-ngram": llama_ngram, "neuralsplice": neuralsplice, "magnitude": magnitude}
                    run = other.get(engine) or (kvlm if engine.startswith("kvlm") else llama if engine.startswith("llama") else ollama)
                    with Memory() as memory:
                        rows = run(model, engine.endswith("plain"), HERE / f"{name}.txt", a.runs, a.max)
                    first = sorted(r[2] for r in median(rows, 2))
                    each = [r[3] / r[4] for r in median(rows, 4)]
                    r = dict(writing=speed(rows, 3, 4), reading=speed(rows, 1, 2), first_token=first[len(first) // 2],
                             memory=memory.most, each=each, rows=rows)
                    results[f"{model} {name} {engine}"] = r
                    print(f"{model:11} {name:6} {engine:15} writing {r['writing']:6.1f} tok/s   reading {r['reading']:7.0f} tok/s   "
                          f"first token {r['first_token'] * 1000:5.0f} ms   memory {r['memory']:5} MB   "
                          + " ".join(f"{x:.0f}" for x in each), flush=True)
                    if a.json:
                        old = json.loads(a.json.read_text()) if a.json.exists() else {}
                        a.json.write_text(json.dumps(old | results))
