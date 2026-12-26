//! `kvlm-cli`: the engine without the window.

mod server;

use anyhow::{Context, Result, bail};
use kvlm_core::{
    Engine, EngineOptions, Event, GenParams, KvPrecision, Model, SamplingParams, Speculation,
    chat::{Message, Role, build_prompt},
    fetch, gpu, library, looped,
    tokenizer::Reader,
};
use std::io::Write;

const HELP: &str = "\
kvlm-cli download                 fetch the model (1.28 GB)
kvlm-cli devices                  list the GPUs
kvlm-cli models                   list the models on this computer, Ollama's included
kvlm-cli run [options] <message>  answer one message
kvlm-cli bench [options] <file>   time every prompt in a file, one per line, \\n for line breaks
kvlm-cli serve [options]          answer other programs on this computer like Ollama does
kvlm-cli convert <folder>         shrink a published DFlash 2 or DSpine drafter for the model --model,
                                or a LoopRes model (--model: a Qwen3 for its vocabulary)
kvlm-cli solve <puzzle or file>   solve a puzzle with a looped network, no model needed

  --model <name or file>          a name from `models`, or a GGUF file (default: lfm3:1.7b)
  --draft adaptive|always|off     drafting with DFlash 2 or DSpine (default: adaptive)
  --kv f16|q8|mixed|q4            conversation cache format (default: q8)
  --device <n>                    GPU number from `devices`
  --max <n>                       longest reply in tokens (run: 4096, bench: 384)
  --runs <n>                      timed runs of each prompt (default: 3)
  --port <n>                      serve: port to listen on (default: 11434, Ollama's; 11435 if taken)
  --no-disk                       do not keep long prompts on disk (bench: --disk to do so)
  --no-copy                       never copy drafts from earlier text
  --greedy                        always take the likeliest token (bench does)
  --no-think                      answer without reasoning first
  --net <name>                    solve: run this network on its raw input format, unchecked";

struct Options {
    model: String,
    draft: Speculation,
    kv: KvPrecision,
    device: Option<usize>,
    max: Option<usize>,
    runs: usize,
    port: Option<u16>,
    copy: bool,
    /// Keep long prompts on disk. By default all commands but `bench` do.
    disk: Option<bool>,
    greedy: bool,
    thinking: bool,
    net: Option<String>,
    rest: Vec<String>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut o = Options {
        model: library::DEFAULT.into(),
        draft: Speculation::Adaptive,
        kv: KvPrecision::default(),
        device: None,
        max: None,
        runs: 3,
        port: None,
        copy: true,
        disk: None,
        greedy: false,
        thinking: true,
        net: None,
        rest: vec![],
    };
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" => o.model = value()?,
            "--draft" => {
                o.draft = match value()?.as_str() {
                    "adaptive" => Speculation::Adaptive,
                    "always" => Speculation::Always,
                    "off" => Speculation::Off,
                    v => bail!("unknown --draft {v}"),
                }
            }
            "--kv" => {
                o.kv = match value()?.as_str() {
                    "f16" => KvPrecision::F16,
                    "q8" => KvPrecision::Q8,
                    "mixed" => KvPrecision::Mixed,
                    "q4" => KvPrecision::Q4,
                    v => bail!("unknown --kv {v}"),
                }
            }
            "--device" => o.device = Some(value()?.parse()?),
            "--max" => o.max = Some(value()?.parse()?),
            "--runs" => o.runs = value()?.parse::<usize>()?.max(1),
            "--net" => o.net = Some(value()?),
            "--port" => o.port = Some(value()?.parse()?),
            "--no-copy" => o.copy = false,
            "--no-disk" => o.disk = Some(false),
            "--disk" => o.disk = Some(true),
            "--greedy" => o.greedy = true,
            "--no-think" => o.thinking = false,
            _ if a.starts_with("--") => bail!("unknown option {a}"),
            _ => o.rest.push(a),
        }
    }
    Ok(o)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let o = parse(args)?;
    match command.as_str() {
        "download" => download(),
        "devices" => {
            for d in gpu::list_devices() {
                println!("{}  {} ({}{})", d.index, d.name, d.backend, if d.discrete { ", discrete" } else { "" });
            }
            Ok(())
        }
        "models" => {
            for m in library::list() {
                println!("{:<32} {:>6.2} GB{}", m.name, m.bytes as f64 / 1e9, if m.draft.is_some() { "  with a drafter" } else { "" });
            }
            Ok(())
        }
        "run" if !o.rest.is_empty() => run(&o),
        "bench" if o.rest.len() == 1 => bench(&o),
        "serve" if o.rest.is_empty() => {
            let port = server::listen(o.port)?;
            let engine = EngineOptions { device: o.device, kv: o.kv, prompts: saved(&o), ..Default::default() };
            server::serve(port, server::Settings { model: find(&o)?, engine, draft: o.draft, copy: o.copy })
        }
        "convert" if o.rest.len() == 1 => {
            let from = std::path::Path::new(&o.rest[0]);
            let name = from.canonicalize().ok().and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
            let to = kvlm_core::fetch::models_dir().join("drafters");
            std::fs::create_dir_all(&to)?;
            let to = to.join(format!("{}.gguf", name.context("which folder?")?));
            let model = kvlm_core::gguf::Gguf::open(find(&o)?.path)?;
            kvlm_core::convert::folder(from, &to, &model)?;
            println!("{}  {:.2} GB", to.display(), std::fs::metadata(&to)?.len() as f64 / 1e9);
            Ok(())
        }
        "solve" if o.rest.len() == 1 => solve(&o),
        _ => {
            println!("{HELP}");
            Ok(())
        }
    }
}

fn download() -> Result<()> {
    let dir = fetch::models_dir();
    let mut shown = u64::MAX;
    fetch::download(&dir, |done, total| {
        if done * 100 / total != shown {
            shown = done * 100 / total;
            eprint!("\r{shown}% of {:.2} GB", total as f64 / 1e9);
        }
        true
    })?;
    eprintln!("\rThe model is in {}", dir.display());
    Ok(())
}

fn find(o: &Options) -> Result<Model> {
    if o.model == library::DEFAULT && library::default_model().is_none() {
        bail!("the model is not in {}; run `kvlm-cli download` first", fetch::models_dir().display());
    }
    library::find(&o.model)
}

fn load(o: &Options) -> Result<Engine> {
    let m = find(o)?;
    let draft = m.draft.filter(|_| o.draft != Speculation::Off);
    Engine::load(&EngineOptions { model: m.path, draft, device: o.device, kv: o.kv, prompts: saved(o) }, |_| {})
}

/// Where to keep the caches of long prompts. A benchmark measures reading, so it has to be asked.
fn saved(o: &Options) -> Option<std::path::PathBuf> {
    o.disk.unwrap_or(std::env::args().nth(1).as_deref() != Some("bench")).then(kvlm_core::prompts::default_dir)
}

fn run(o: &Options) -> Result<()> {
    let mut e = load(o)?;
    let prompt = build_prompt(&e.tokenizer, &[Message::new(Role::User, o.rest.join(" "))], o.thinking)?;
    let sampling = if o.greedy { SamplingParams::greedy() } else { SamplingParams::recommended(&e.config().arch, e.tokenizer.reasons(o.thinking)) };
    let params = GenParams { sampling, speculation: o.draft, max_tokens: o.max.unwrap_or(4096), copy_drafts: o.copy, ..Default::default() };
    let tok = e.tokenizer.clone();
    let mut reader = Reader::new(tok.clone(), tok.reasons(o.thinking));
    let stats = e.generate(&prompt, &params, |ev| {
        if let Event::Tokens { ids, .. } = ev {
            let text: String = ids.iter().filter(|&&t| !tok.is_end(t)).map(|&t| reader.push(t)).collect();
            print!("{text}");
            // A closed pipe means nobody is reading any more.
            return std::io::stdout().flush().is_ok();
        }
        true
    })?;
    eprintln!(
        "\n\n{} tokens at {:.0} tokens/s, prompt of {} at {:.0} tokens/s, {:.2} GB of graphics memory",
        stats.generated,
        stats.decode_speed(),
        stats.prompt_tokens,
        stats.prompt_speed(),
        stats.memory.total() as f64 / 1e9
    );
    Ok(())
}

/// Tab-separated results, one line per run, so that a script can read them.
fn bench(o: &Options) -> Result<()> {
    let prompts = std::fs::read_to_string(&o.rest[0]).with_context(|| format!("cannot read {}", o.rest[0]))?;
    let mut e = load(o)?;
    let params = GenParams {
        sampling: SamplingParams::greedy(),
        speculation: o.draft,
        max_tokens: o.max.unwrap_or(384),
        copy_drafts: o.copy,
        ..Default::default()
    };
    // Let the GPU reach its working clock and compile every shader before timing.
    let warm = build_prompt(&e.tokenizer, &[Message::new(Role::User, "Count from one to fifty.")], true)?;
    e.generate(&warm, &params, |_| true)?;
    e.reset();
    e.warm_up(|| true)?;
    println!("prompt\trun\tprompt_tokens\tprompt_seconds\tgenerated\tdecode_seconds\ttokens_per_round");
    for (i, p) in prompts.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let ids = build_prompt(&e.tokenizer, &[Message::new(Role::User, p.replace("\\n", "\n"))], o.thinking)?;
        for run in 0..o.runs {
            e.reset();
            let s = e.generate(&ids, &params, |_| true)?;
            println!(
                "{i}\t{run}\t{}\t{:.5}\t{}\t{:.5}\t{:.2}",
                s.prompt_tokens,
                s.prompt_seconds,
                s.generated,
                s.decode_seconds,
                s.tokens_per_round()
            );
        }
    }
    Ok(())
}

fn solve(o: &Options) -> Result<()> {
    let arg = &o.rest[0];
    let input = if std::path::Path::new(arg).is_file() { std::fs::read_to_string(arg)?.replace('\r', "") } else { arg.clone() };
    if let Some(name) = &o.net {
        let start = std::time::Instant::now();
        let r = looped::run(name, input.strip_suffix('\n').unwrap_or(&input), &|| true)?;
        println!("{}", r.answer);
        eprintln!("{} loops of {} weights in {:.3} s", r.loops, r.weights, start.elapsed().as_secs_f64());
        return Ok(());
    }
    let puzzle = looped::Puzzle::find(&input).context("this is not a puzzle the bundled networks can solve")?;
    let s = puzzle.solve(&|| true)?;
    println!("{}", s.markdown);
    eprintln!("\n{}: {} loops of {} weights in {:.3} s, answer checked", s.title, s.loops, s.weights, s.seconds);
    Ok(())
}
