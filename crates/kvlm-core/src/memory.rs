//! What KVLM remembers about the user from one chat to the next.
//!
//! After a reply, and only when nobody waits, the model writes down lasting facts from the
//! user's last message. Each gets a few words that say when it helps, so that "What should I
//! cook?" later finds "is vegetarian" by comparing words, without a second model. The few facts
//! that fit a question go behind it. If none fits, nothing is added.
//!
//! The store is one small file of fixed size on this computer. A new fact replaces an older one
//! about the same subject, but never one from a better source. The idea of such a small memory
//! outside the model is from MemKernel (MIT, github.com/flufy3d/MemKernel).

use crate::{
    Engine, Event, GenParams, SamplingParams,
    chat::{Message, Role, build_prompt},
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, time::UNIX_EPOCH};

/// The file never grows beyond this.
pub const LIMIT: usize = 128 << 10;
/// About 500 tokens.
const NOTE_BYTES: usize = 2000;
const FACT_BYTES: usize = 300;

/// Who said it. Better sources come later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    Assistant,
    Tool,
    User,
}

const SOURCES: [(Source, &str); 3] = [(Source::Assistant, "assistant"), (Source::Tool, "tool"), (Source::User, "user")];

#[derive(Clone, Debug, PartialEq)]
pub struct Fact {
    /// What it is about, such as "diet". There is one fact for each subject.
    pub subject: String,
    pub text: String,
    /// Words for the situations in which it helps.
    pub topics: String,
    pub source: Source,
    /// Seconds since 1970 when it was learned or last helped.
    pub used: u64,
}

impl Fact {
    fn bytes(&self) -> usize {
        // The names of the fields and the quotes around them.
        self.subject.len() + self.text.len() + self.topics.len() + 100
    }
}

pub struct Memory {
    path: PathBuf,
    facts: Vec<Fact>,
}

pub fn default_path() -> PathBuf {
    let models = crate::fetch::models_dir();
    models.parent().unwrap_or(&models).join("memory.json")
}

fn now() -> u64 {
    UNIX_EPOCH.elapsed().map_or(0, |d| d.as_secs())
}

impl Memory {
    /// An unreadable file is an error, so that it is not overwritten.
    pub fn open(path: &Path) -> Result<Self> {
        let mut facts = vec![];
        if path.exists() {
            let list: Value = serde_json::from_slice(&std::fs::read(path)?).with_context(|| format!("{} is damaged", path.display()))?;
            for f in list.as_array().into_iter().flatten() {
                let text = |name: &str| f[name].as_str().unwrap_or_default().to_owned();
                let source = SOURCES.iter().find(|s| f["source"] == s.1).map_or(Source::Assistant, |s| s.0);
                facts.push(Fact {
                    subject: text("subject"),
                    text: text("text"),
                    topics: text("topics"),
                    source,
                    used: f["used"].as_u64().unwrap_or(0),
                });
            }
        }
        Ok(Self { path: path.into(), facts })
    }

    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }

    /// Forget one fact.
    pub fn forget(&mut self, subject: &str) -> Result<()> {
        self.facts.retain(|f| f.subject != subject);
        self.save()
    }

    pub fn forget_all(&mut self) -> Result<()> {
        self.facts.clear();
        self.save()
    }

    /// Returns how many of the facts were new.
    pub fn learn(&mut self, facts: Vec<Fact>) -> Result<usize> {
        let mut new = 0;
        for mut f in facts {
            if let Some(old) = self.facts.iter().position(|o| o.subject == f.subject) {
                if self.facts[old].source > f.source || self.facts[old].text.contains(&f.text) {
                    continue;
                }
                let old = self.facts.remove(old);
                // A home is left behind. A second fact about work or a dog may well add to the first.
                let both = format!("{}; earlier: {}", f.text, old.text);
                if !matches!(f.subject.as_str(), "home" | "name") && !f.text.contains(&old.text) && both.len() <= FACT_BYTES {
                    f.text = both;
                }
            }
            self.facts.push(f);
            new += 1;
        }
        // Full: what has not helped for the longest time goes, what the user did not say first.
        while self.facts.iter().map(Fact::bytes).sum::<usize>() > LIMIT {
            let last = (0..self.facts.len()).min_by_key(|&i| (self.facts[i].source, self.facts[i].used)).expect("a full store has facts");
            self.facts.remove(last);
        }
        if new > 0 {
            self.save()?;
        }
        Ok(new)
    }

    fn save(&self) -> Result<()> {
        let list: Vec<Value> = self
            .facts
            .iter()
            .map(|f| {
                let source = SOURCES.iter().find(|s| s.0 == f.source).map(|s| s.1);
                json!({ "subject": f.subject, "text": f.text, "topics": f.topics, "source": source, "used": f.used })
            })
            .collect();
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Written beside it first, so that a crash cannot damage the old file.
        let part = self.path.with_extension("part");
        std::fs::write(&part, serde_json::to_vec_pretty(&list)?)?;
        std::fs::rename(&part, &self.path).context("the memory could not be saved")
    }

    /// The facts that fit a question, best first.
    pub fn find(&self, question: &str) -> Vec<&Fact> {
        let asked: HashSet<String> = words(question).collect();
        let facts: Vec<[HashSet<String>; 2]> =
            self.facts.iter().map(|f| [words(&format!("{} {}", f.subject, f.text)).collect(), words(&f.topics).collect()]).collect();
        let mut common: HashMap<&str, usize> = HashMap::new();
        for w in facts.iter().flat_map(|[a, b]| a.union(b)) {
            *common.entry(w).or_default() += 1;
        }
        let mut found: Vec<(f32, usize)> = facts
            .iter()
            .enumerate()
            .filter_map(|(i, [own, topics])| {
                // A word that many facts share says little. The words of the fact itself say more
                // than those the model made up for it.
                let score: f32 = asked
                    .iter()
                    .map(|w| {
                        let weight = if own.contains(w) { 1.0 } else if topics.contains(w) { 0.7 } else { 0.0 };
                        weight / (common.get(w.as_str()).copied().unwrap_or(1) as f32).sqrt()
                    })
                    .sum();
                (score >= 0.3).then_some((score, i))
            })
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.into_iter().map(|(_, i)| &self.facts[i]).collect()
    }

    /// Text to put behind a question, or nothing if no fact fits.
    pub fn recall(&mut self, question: &str) -> Option<String> {
        let mut note = String::from("\n\n(From earlier chats, only for use if it helps:");
        let mut used = vec![];
        for f in self.find(question) {
            let line = format!("\n- my {}: {}", f.subject, f.text);
            if note.len() + line.len() > NOTE_BYTES {
                break;
            }
            note.push_str(&line);
            used.push(f.subject.clone());
        }
        if used.is_empty() {
            return None;
        }
        for f in self.facts.iter_mut().filter(|f| used.contains(&f.subject)) {
            f.used = now();
        }
        // Only the time of last use changes. Losing that does no harm.
        let _ = self.save();
        Some(note + ")")
    }
}

/// Lower-case words that mean something, without common endings.
fn words(text: &str) -> impl Iterator<Item = String> {
    const COMMON: &str = " a an the of in on at to for from with without and or but if is are was were be been do does did can could \
        should would will may might must i me my mine we our us you your it its this that these those what which who whom when where \
        why how much many first some any not no yes please there here about into than then so as by up out have has had get got \
        make give tell say want need like good best new use help thing user write explain list time one two ";
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 1 && !COMMON.contains(&format!(" {w} ")))
        .map(|w| {
            let mut w = w.to_owned();
            for end in ["ing", "ed", "es", "s", "e"] {
                if w.is_ascii() && w.len() >= end.len() + 3 && w.ends_with(end) && !w.ends_with("ss") {
                    w.truncate(w.len() - end.len());
                    break;
                }
            }
            // "running" and "run"
            let b = w.as_bytes();
            if w.is_ascii() && b.len() > 3 && b[b.len() - 1] == b[b.len() - 2] && !matches!(b[b.len() - 1], b's' | b'l' | b'e') {
                w.pop();
            }
            w
        })
        .collect::<Vec<_>>()
        .into_iter()
}

/// What a message tells about the user: its sentences in the first person that are neither
/// questions nor orders. Empty if it is not worth asking the model about.
pub fn told(text: &str) -> String {
    const OWN: [&str; 10] = [" i ", " i'm ", " i'd ", " i've ", " my ", " me ", " mine ", " we ", " our ", " remember "];
    const ORDERS: [&str; 10] =
        ["i need ", "i want you ", "i'd like you ", "give me ", "help me ", "tell me ", "show me ", "can you ", "write ", "fix "];
    if text.len() > 4000 {
        return String::new();
    }
    let tells = |s: &&str| {
        let plain = s.to_lowercase().replace('’', "'").replace(|c: char| !c.is_alphanumeric() && c != '\'', " ");
        let plain = format!(" {} ", plain.split_whitespace().collect::<Vec<_>>().join(" "));
        !s.trim_end().ends_with('?') && OWN.iter().any(|w| plain.contains(w)) && !ORDERS.iter().any(|w| plain[1..].starts_with(w))
    };
    text.split_inclusive(['.', '!', '?', '\n']).filter(tells).map(str::trim).collect::<Vec<_>>().join(" ")
}

/// Asks the model for the facts in one message of the user.
pub fn question(text: &str) -> Vec<Message> {
    let system = "You keep notes about a user. Read the user's message and write down only lasting facts that the user states about \
        themselves: name, home, work, family, pets, diet, health, hobbies, belongings, skills, projects, plans, and how they like \
        answers. Do not note what the user asks for now, and do not guess.\n\
        Write one line for each fact, with all names and numbers: subject | fact | six words for situations where it helps\n\
        If there is no such fact, write only: NONE";
    let example = |user: &str, reply: &str| [Message::new(Role::User, user), Message::new(Role::Assistant, reply)];
    let mut m = vec![Message::new(Role::System, system)];
    m.extend(example(
        "Message: I'm allergic to nuts, and my son Leo turns 6 on Friday.",
        "allergy | allergic to nuts | cooking, food, recipe, restaurant, snack, baking\n\
         son | Leo, turns 6 | family, children, gift, birthday, party, school",
    ));
    m.extend(example("Message: My code gives an error.", "NONE"));
    m.extend(example(
        "Message: My camera is a Canon R6 with a 35 mm lens and it is broken.",
        "camera | Canon R6 with a 35 mm lens, broken | photo, picture, travel, equipment, repair, video",
    ));
    m.extend(example(
        "Message: I'm Priya, I teach maths and I'm learning to ski.",
        "name | Priya | name, greeting, letter, email, signature, introduction\n\
         work | teaches maths | job, school, work, colleagues, career, lesson\n\
         hobby | learning to ski | sport, winter, holiday, training, travel, equipment",
    ));
    m.push(Message::new(Role::User, format!("Message: {text}")));
    m
}

/// Let the model note the facts in a message of the user. Stops without any when `go_on` says
/// no. The engine has to read the conversation again afterwards.
pub fn notice(e: &mut Engine, text: &str, mut go_on: impl FnMut() -> bool) -> Result<Vec<Fact>> {
    let text = &told(text);
    if text.is_empty() || !go_on() {
        return Ok(vec![]);
    }
    let prompt = build_prompt(&e.tokenizer, &question(text), false)?;
    let params = GenParams { sampling: SamplingParams::greedy(), max_tokens: 200, ..GenParams::default() };
    let (mut ids, mut done, mut stopped) = (vec![], false, false);
    let tokenizer = e.tokenizer.clone();
    e.generate(&prompt, &params, |ev| {
        if let Event::Tokens { ids: new, .. } = ev {
            ids.extend_from_slice(new);
            // Small models go on to explain themselves, or start again.
            done = notes(&tokenizer.decode(&ids)).1;
        }
        stopped = stopped || !go_on();
        !done && !stopped
    })?;
    if stopped {
        return Ok(vec![]);
    }
    Ok(read_facts(&e.tokenizer.decode(&ids), text, Source::User))
}

/// The notes at the start of an answer, and whether anything follows them.
fn notes(reply: &str) -> (&str, bool) {
    let reply = reply.trim_start();
    let end = ["\n\n", "</think>"].iter().filter_map(|e| reply.find(e)).min();
    (&reply[..end.unwrap_or(reply.len())], end.is_some())
}

/// The facts in the model's answer to [`question`] about `text`.
pub fn read_facts(reply: &str, text: &str, source: Source) -> Vec<Fact> {
    let said: HashSet<String> = words(text).collect();
    let mut facts: Vec<Fact> = vec![];
    for line in notes(reply).0.lines() {
        let mut parts = line.trim().trim_start_matches(['-', '*', ' ']).split('|').map(str::trim);
        let (Some(subject), Some(fact), topics) = (parts.next(), parts.next(), parts.next().unwrap_or("")) else { continue };
        // One name for each thing that can only change, so that news replaces what was known.
        let subject = match subject.to_lowercase().as_str() {
            "location" | "city" | "residence" | "address" => "home".to_owned(),
            "job" | "profession" | "occupation" => "work".to_owned(),
            other => other.to_owned(),
        };
        // A few different words are enough.
        let mut different: Vec<&str> = vec![];
        for t in topics.split(',').map(str::trim) {
            if !t.is_empty() && different.len() < 10 && !different.contains(&t) {
                different.push(t);
            }
        }
        // What a small model may forget to name.
        let more: &[&str] = match subject.as_str() {
            "diet" | "allergy" | "food" => &["cooking", "recipe", "eat", "dinner", "lunch", "restaurant"],
            "home" => &["near", "nearby", "local", "weather", "visit"],
            _ => &[],
        };
        different.extend(more.iter().filter(|w| !topics.contains(**w)));
        let topics = different.join(", ");
        let fits = !subject.is_empty() && subject.len() <= 40 && !fact.is_empty() && fact.len() <= FACT_BYTES && topics.len() <= FACT_BYTES;
        // Small models make things up or repeat the example. A fact has to use the user's words.
        let own: Vec<String> = words(fact).collect();
        let heard = own.iter().filter(|w| said.contains(*w)).count();
        if fits && heard > 0 && heard * 2 >= own.len() && facts.len() < 8 && facts.iter().all(|f| f.subject != subject) {
            facts.push(Fact { subject, text: fact.into(), topics, source, used: now() });
        }
    }
    // The only fact of a message: the user's own words lose no details.
    if let [f] = &mut facts[..]
        && text.len() <= FACT_BYTES
        && source == Source::User
    {
        f.text = text.trim().into();
    }
    facts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(subject: &str, text: &str, topics: &str, source: Source) -> Fact {
        Fact { subject: subject.into(), text: text.into(), topics: topics.into(), source, used: 1 }
    }

    fn store(name: &str) -> Memory {
        let path = std::env::temp_dir().join(format!("kvlm-memory-{}-{name}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        Memory::open(&path).unwrap()
    }

    #[test]
    fn finds_only_what_fits() {
        let mut m = store("find");
        m.learn(vec![
            fact("diet", "vegetarian", "cooking, food, recipe, restaurant", Source::User),
            fact("dog", "a beagle called Biscuit", "pets, walks, vet", Source::User),
        ])
        .unwrap();
        assert!(m.recall("What should I cook tonight?").unwrap().contains("vegetarian"));
        assert!(!m.recall("Which food suits me?").unwrap().contains("beagle"));
        assert_eq!(m.recall("Why is the sky blue?"), None);
        // It is still there after a restart.
        assert_eq!(Memory::open(&m.path).unwrap().facts(), m.facts());
        let _ = std::fs::remove_file(&m.path);
    }

    #[test]
    fn a_newer_fact_wins_but_not_against_the_user() {
        let mut m = store("rank");
        m.learn(vec![fact("home", "Lisbon", "", Source::User)]).unwrap();
        assert_eq!(m.learn(vec![fact("home", "Paris", "", Source::Tool)]).unwrap(), 0);
        assert_eq!(m.learn(vec![fact("home", "Porto", "", Source::User)]).unwrap(), 1);
        assert_eq!(m.facts()[0].text, "Porto");
        let many = (0..900).map(|i| fact(&format!("thing {i}"), &"x".repeat(100), "", Source::Tool)).collect();
        m.learn(many).unwrap();
        assert!(std::fs::metadata(&m.path).unwrap().len() <= LIMIT as u64 + 40_000);
        assert_eq!(m.facts()[0].text, "Porto");
        let _ = std::fs::remove_file(&m.path);
    }

    #[test]
    fn reads_only_what_was_said() {
        let text = "I'm Dana and I work as a nurse. What helps against headaches?";
        let reply = "name | Dana | greeting, letter\njob | works as a nurse | work, shifts\nallergy | allergic to nuts | food, snack\nNONE";
        let facts = read_facts(reply, text, Source::User);
        assert_eq!(facts.iter().map(|f| f.subject.as_str()).collect::<Vec<_>>(), ["name", "work"]);
        assert!(!told(text).is_empty() && told("Why is the sky blue?").is_empty());
        assert_eq!(told("My dog is old. Can I help my dog? I need a poem."), "My dog is old.");
    }
}
