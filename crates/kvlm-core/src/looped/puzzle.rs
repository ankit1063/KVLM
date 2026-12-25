//! Finds puzzles in messages, checks what the networks answer, and writes the reply.

use super::net;
use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use std::{
    collections::{HashMap, VecDeque},
    time::Instant,
};

/// A puzzle one of the networks can solve, already in that network's input format.
#[derive(Debug, Clone, PartialEq)]
pub enum Puzzle {
    /// Square rows of `#`, space, `S` and `G`, and the size the person wrote (rows, columns).
    Maze(Vec<String>, (usize, usize)),
    /// 81 digits, 0 for an empty cell.
    Sudoku(String),
    /// Number of disks.
    Hanoi(usize),
    /// Checkers per side.
    Checker(usize),
    Parity(String),
    Graph(String),
    Chains(String),
    Boolean(String),
    Brackets(String),
}

/// A checked answer.
pub struct Solution {
    /// What the network solves, for display.
    pub title: &'static str,
    /// The reply, in Markdown.
    pub markdown: String,
    pub loops: usize,
    pub weights: usize,
    pub seconds: f64,
}

/// Moves shown in a reply. Longer lists are cut.
const SHOWN: usize = 127;

fn capture(pattern: &str, text: &str) -> Option<String> {
    Regex::new(pattern).ok()?.captures(text).ok()??.get(1).map(|m| m.as_str().to_owned())
}

fn matches(pattern: &str, text: &str) -> bool {
    Regex::new(pattern).is_ok_and(|r| r.is_match(text).unwrap_or(false))
}

impl Puzzle {
    /// Recognise a puzzle. Strict on purpose: a missed puzzle still gets the model's reply, but
    /// a question *about* a puzzle must never be mistaken for one.
    pub fn find(message: &str) -> Option<Self> {
        let is_grid = |l: &str| l.len() > 2 && l.contains('#') && l.chars().all(|c| "#. SG".contains(c));
        let prose: String = message.lines().filter(|l| !is_grid(l)).collect::<Vec<_>>().join("\n");
        let about = r"(?i)\b(code|program|function|script|python|rust|javascript|algorithm|explain|why|how (many|do|does|can|would)|generate|create|minimum|fewest)\b";
        if matches(about, &prose) {
            return None;
        }
        let text = message.trim();
        Self::maze(message)
            .or_else(|| Self::sudoku(message))
            .or_else(|| {
                let n = |name: &str, unit: &str, most: usize| {
                    let numbers = Regex::new(r"\d+").ok()?.find_iter(text).count();
                    let asked = text.len() < 200 && numbers == 1 && matches(name, text);
                    // Another start or goal than the usual one is a different puzzle.
                    let usual = !matches(r"(?i)\b(middle|(to|from|onto) (the )?(peg |rod |tower )?B)\b", text);
                    let n = capture(&format!(r"(?i)(\d+)[ -]*{unit}"), text)?.parse().ok()?;
                    (asked && usual && (1..=most).contains(&n)).then_some(n)
                };
                n(r"(?i)\btowers? of hanoi\b", "(?:disks?|discs?)", 20)
                    .map(Self::Hanoi)
                    .or_else(|| n(r"(?i)\bchecker'?s? jumping\b", "(?:checkers?|pieces?|per side)", 40).map(Self::Checker))
            })
            .or_else(|| capture(r"(?i)^(?:what is |what's |find |compute )?(?:the )?parity of `?([01]{1,4000})`?\s*[?.]?$", text).map(Self::Parity))
            .or_else(|| matches(r"^(\d+(>\d+)?\s+)+\?\s*\d+\s+\d+$", text).then(|| Self::Graph(text.into())))
            .or_else(|| matches(r"^(x\d+ = (\d+|x\d+ [+-] \d+)\s*[;\n]\s*)+\? x\d+$", text).then(|| Self::Chains(text.into())))
            .or_else(|| {
                let body = text.trim_end_matches(['=', '?', ' ']);
                let body = body.strip_suffix(" is").unwrap_or(body);
                let ok = matches(r"^(\s|\(|\)|\b(True|False|and|or|not)\b)+$", body) && matches(r"\b(and|or|not)\b", body);
                boolean(body).filter(|_| ok)?;
                let spaced = body.replace('(', " ( ").replace(')', " ) ");
                Some(Self::Boolean(format!("{} is", spaced.split_whitespace().collect::<Vec<_>>().join(" "))))
            })
            .or_else(|| {
                let open = capture(r"(?i)^(?:complete the rest of the sequence, making sure that the parentheses are closed properly\. input:|close (?:the|these) brackets:?)\s*([\[\](){}<>\s]+)$", text)?;
                let spaced: Vec<String> = open.chars().filter(|c| !c.is_whitespace()).map(String::from).collect();
                closing(&open).filter(|c| !c.is_empty())?;
                Some(Self::Brackets(spaced.join(" ")))
            })
    }

    /// A block of lines made of walls, open cells (space or dot), one S and one G.
    fn maze(message: &str) -> Option<Self> {
        let lines: Vec<&str> = message.lines().map(str::trim_end).collect();
        let is_row = |l: &&str| l.len() > 2 && l.chars().all(|c| "#. SG".contains(c));
        let block = lines.split(|l| !is_row(l)).max_by_key(|b| b.len())?;
        let count = |c: char| block.iter().map(|l| l.matches(c).count()).sum::<usize>();
        if block.len() < 3 || count('S') != 1 || count('G') != 1 || count('#') == 0 {
            return None;
        }
        let (height, width) = (block.len(), block.iter().map(|l| l.len()).max()?);
        let n = height.max(width);
        // The network reads squares, so the rest is filled with wall.
        let mut rows: Vec<String> = block.iter().map(|l| format!("{:<width$}{}", l.replace('.', " "), "#".repeat(n - width))).collect();
        rows.resize(n, "#".repeat(n));
        (n <= 128).then_some(Self::Maze(rows, (height, width)))
    }

    /// 81 cells, in one run or as nine rows with any of the usual separators.
    fn sudoku(message: &str) -> Option<Self> {
        let clean = |l: &str| l.chars().filter(|c| !" |,\t".contains(*c)).collect::<String>();
        let is_cells = |l: &str| !l.is_empty() && l.chars().all(|c| c.is_ascii_digit() || "._*".contains(c));
        let lines: Vec<String> = message.lines().map(clean).collect();
        let one = message.split_whitespace().find(|w| w.len() == 81 && is_cells(w)).map(str::to_owned);
        let rows: Vec<&String> = lines.iter().filter(|l| l.len() == 9 && is_cells(l)).collect();
        let cells = one.or_else(|| (rows.len() == 9).then(|| rows.into_iter().cloned().collect()))?;
        let cells: String = cells.chars().map(|c| if c.is_ascii_digit() { c } else { '0' }).collect();
        let given = cells.bytes().filter(|c| *c != b'0').count();
        // 17 givens are the fewest that can fix a unique solution.
        ((17..81).contains(&given) && consistent(cells.as_bytes())).then_some(Self::Sudoku(cells))
    }

    fn input(&self) -> (&'static str, &'static str, String) {
        match self {
            Self::Maze(rows, _) => ("maze", "Shortest path through a maze", rows.join("\n")),
            Self::Sudoku(c) => {
                let rows: Vec<&str> = (0..9).map(|r| &c[r * 9..r * 9 + 9]).collect();
                ("sudoku", "Sudoku", format!("Solve this Sudoku:\n{}", rows.join("\n")))
            }
            Self::Hanoi(n) => ("hanoi", "Tower of Hanoi", n.to_string()),
            Self::Checker(n) => ("checker", "Checker jumping", n.to_string()),
            Self::Parity(b) => ("parity", "Parity", b.clone()),
            Self::Graph(g) => ("graph", "Shortest path in a graph", g.clone()),
            Self::Chains(c) => ("chains", "Chain of assignments", c.clone()),
            Self::Boolean(b) => ("boolean_expressions", "Boolean expression", b.clone()),
            Self::Brackets(b) => (
                "dyck_languages",
                "Closing brackets",
                format!("Complete the rest of the sequence, making sure that the parentheses are closed properly. Input: {b}"),
            ),
        }
    }

    /// Run the network and check its answer. `go_on` returning `false` cancels.
    pub fn solve(&self, go_on: &dyn Fn() -> bool) -> Result<Solution> {
        let start = Instant::now();
        let (network, title, input) = self.input();
        let run = net::run(network, &input, go_on)?;
        let markdown = self.check(run.answer.trim()).context("the network's answer failed the check")?;
        Ok(Solution { title, markdown, loops: run.loops, weights: run.weights, seconds: start.elapsed().as_secs_f64() })
    }

    /// Verify an answer without the network, and write it up.
    fn check(&self, answer: &str) -> Result<String> {
        Ok(match self {
            Self::Maze(rows, (height, width)) => {
                let steps = check_maze(rows, answer)?;
                let shown: Vec<&str> = answer.lines().take(*height).map(|l| l[..*width].trim_end()).collect();
                format!("The shortest path from S to G takes **{steps} steps**. It is marked with `o`.\n\n```text\n{}\n```", shown.join("\n"))
            }
            Self::Sudoku(given) => {
                let a = answer.as_bytes();
                let kept = given.bytes().zip(a).all(|(g, a)| g == b'0' || g == *a);
                ensure!(a.len() == 81 && !a.contains(&b'0') && kept && consistent(a), "not a solution");
                let mut out = String::new();
                for r in 0..9 {
                    if r % 3 == 0 && r > 0 {
                        out += "------+-------+------\n";
                    }
                    let row: Vec<&str> = (0..9).map(|c| &answer[r * 9 + c..r * 9 + c + 1]).collect();
                    out += &format!("{}\n", row.chunks(3).map(|b| b.join(" ")).collect::<Vec<_>>().join(" | "));
                }
                format!("The solved grid:\n\n```text\n{out}```")
            }
            Self::Hanoi(n) => {
                let moves = triples(answer)?;
                let mut pegs = [(1..=*n).rev().collect::<Vec<_>>(), vec![], vec![]];
                let mut lines = vec![];
                for m in &moves {
                    let (disk, from, to): (usize, usize, usize) = (m[0].parse()?, m[1].parse()?, m[2].parse()?);
                    ensure!(from < 3 && to < 3 && pegs[from].pop() == Some(disk), "illegal move");
                    ensure!(pegs[to].last().is_none_or(|&top| top > disk), "illegal move");
                    pegs[to].push(disk);
                    lines.push(format!("disk {disk}: {} to {}", ["A", "B", "C"][from], ["A", "B", "C"][to]));
                }
                ensure!(pegs[2].len() == *n && moves.len() == (1 << n) - 1, "not the shortest solution");
                format!("Moving all {n} disks from peg A to peg C takes **{} moves**, the fewest possible.\n\n{}", moves.len(), listing(&lines))
            }
            Self::Checker(n) => {
                let moves = triples(answer)?;
                let side = |a: char, b: char| [vec![a; *n], vec!['_'], vec![b; *n]].concat();
                let (mut board, goal) = (side('R', 'B'), side('B', 'R'));
                let mut lines = vec![];
                for m in &moves {
                    let (c, from, to) = (m[0].chars().next().context("empty")?, m[1].parse::<usize>()?, m[2].parse::<usize>()?);
                    let last = board.len();
                    ensure!(from < last && to < last && board[from] == c && board[to] == '_', "illegal move");
                    let forward = if c == 'R' { to as i64 - from as i64 } else { from as i64 - to as i64 };
                    let jumps = forward == 2 && !['_', c].contains(&board[(from + to) / 2]);
                    ensure!(forward == 1 || jumps, "illegal move");
                    board.swap(from, to);
                    lines.push(format!("{c} from {from} to {to}: {}", board.iter().collect::<String>()));
                }
                ensure!(board == goal && moves.len() == (n + 1).pow(2) - 1, "not the shortest solution");
                format!("Swapping {n} red and {n} blue checkers takes **{} moves**, the fewest possible. Places count from 0.\n\n{}", moves.len(), listing(&lines))
            }
            Self::Parity(bits) => {
                let ones = bits.matches('1').count();
                ensure!(answer == (ones % 2).to_string(), "wrong parity");
                format!("The parity is **{answer}**: the number of ones is {}.", if ones % 2 == 1 { "odd" } else { "even" })
            }
            Self::Graph(g) => {
                ensure!(answer == graph_distance(g)?.map_or("unreachable".into(), |d| d.to_string()), "wrong distance");
                match answer {
                    "unreachable" => "There is **no path** between the two nodes.".into(),
                    d => format!("The shortest path has **{d} edges**."),
                }
            }
            Self::Chains(c) => {
                ensure!(answer == chain_value(c)?.to_string(), "wrong value");
                format!("The value is **{answer}**.")
            }
            Self::Boolean(b) => {
                let value = boolean(b.trim_end_matches(" is")).context("not an expression")?;
                ensure!(answer == if value { "True" } else { "False" }, "wrong value");
                format!("The expression is **{answer}**.")
            }
            Self::Brackets(open) => {
                let bare = |s: &str| s.split_whitespace().collect::<String>();
                ensure!(Some(bare(answer)) == closing(open), "wrong brackets");
                format!("These brackets close the sequence:\n\n```text\n{answer}\n```")
            }
        })
    }
}

// ---- checks ----------------------------------------------------------------------------------

/// No digit twice in a row, column or box. Zeros are empty cells.
fn consistent(cells: &[u8]) -> bool {
    let mut seen = [[0u16; 9]; 3];
    cells.iter().enumerate().filter(|(_, c)| **c != b'0').all(|(i, c)| {
        let (r, col, bit) = (i / 9, i % 9, 1 << (c - b'0'));
        [(0, r), (1, col), (2, r / 3 * 3 + col / 3)].iter().all(|&(k, j)| {
            let fresh = seen[k][j] & bit == 0;
            seen[k][j] |= bit;
            fresh
        })
    })
}

/// The marked cells must lead from S to G over open cells, as briefly as possible.
fn check_maze(rows: &[String], answer: &str) -> Result<usize> {
    let n = rows.len();
    let cells = |s: &mut dyn Iterator<Item = &str>| s.flat_map(str::bytes).collect::<Vec<u8>>();
    let (maze, out) = (cells(&mut rows.iter().map(String::as_str)), cells(&mut answer.lines()));
    ensure!(out.len() == n * n, "wrong size");
    ensure!(maze.iter().zip(&out).all(|(m, o)| m == o || (*m, *o) == (b' ', b'o')), "the maze was changed");
    let steps = |open: &dyn Fn(usize) -> bool| -> Option<usize> {
        let (s, g) = (maze.iter().position(|c| *c == b'S')?, maze.iter().position(|c| *c == b'G')?);
        let (mut dist, mut queue) = (HashMap::from([(s, 0)]), VecDeque::from([s]));
        while let Some(p) = queue.pop_front() {
            let (r, c) = (p / n, p % n);
            let next = [(r > 0).then(|| p - n), (r + 1 < n).then(|| p + n), (c > 0).then(|| p - 1), (c + 1 < n).then(|| p + 1)];
            for q in next.into_iter().flatten().filter(|&q| open(q)) {
                if !dist.contains_key(&q) {
                    dist.insert(q, dist[&p] + 1);
                    queue.push_back(q);
                }
            }
        }
        dist.get(&g).copied()
    };
    let best = steps(&|q| maze[q] != b'#').context("there is no path")?;
    let marked = out.iter().filter(|c| **c == b'o').count();
    ensure!(steps(&|q| b"oG".contains(&out[q])) == Some(best) && marked + 1 == best, "not a shortest path");
    Ok(best)
}

/// `[[a, b, c], ...]` as text fields.
fn triples(answer: &str) -> Result<Vec<Vec<String>>> {
    let body = answer.strip_prefix("moves = [").and_then(|a| a.strip_suffix(']')).context("not a list of moves")?;
    body.split("], ")
        .map(|m| {
            let f: Vec<String> = m.trim_matches(['[', ']']).split(", ").map(|v| v.trim_matches('\'').to_owned()).collect();
            ensure!(f.len() == 3 && f.iter().all(|v| !v.is_empty()), "not a move: {m}");
            Ok(f)
        })
        .collect()
}

fn listing(lines: &[String]) -> String {
    let shown: Vec<String> = lines.iter().take(SHOWN).enumerate().map(|(i, l)| format!("{:>3}. {l}", i + 1)).collect();
    let rest = lines.len().saturating_sub(SHOWN);
    let more = if rest > 0 { format!("\n\nThe other {rest} moves were checked too, but are not shown.") } else { String::new() };
    format!("```text\n{}\n```{more}", shown.join("\n"))
}

fn graph_distance(g: &str) -> Result<Option<usize>> {
    let (body, ask) = g.split_once('?').context("no question")?;
    let edges: Vec<(usize, usize)> =
        body.split_whitespace().filter_map(|w| w.split_once('>')).map(|(a, b)| Ok((a.parse()?, b.parse()?))).collect::<Result<_>>()?;
    let ends = ask.split_whitespace().map(str::parse).collect::<Result<Vec<usize>, _>>()?;
    let (mut dist, mut queue) = (HashMap::from([(ends[0], 0)]), VecDeque::from([ends[0]]));
    while let Some(u) = queue.pop_front() {
        for &(_, v) in edges.iter().filter(|e| e.0 == u) {
            if !dist.contains_key(&v) {
                dist.insert(v, dist[&u] + 1);
                queue.push_back(v);
            }
        }
    }
    Ok(dist.get(&ends[1]).copied())
}

fn chain_value(text: &str) -> Result<i64> {
    let mut defs: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut ask = "";
    for part in text.split([';', '\n']).filter(|p| !p.trim().is_empty()) {
        match part.split_whitespace().collect::<Vec<_>>()[..] {
            ["?", x] => ask = x,
            [x, "=", ref v @ ..] => ensure!(defs.insert(x, v.to_vec()).is_none(), "{x} is set twice"),
            _ => {}
        }
    }
    let (mut x, mut sum) = (ask, 0);
    // A chain longer than the number of variables is a circle.
    for _ in 0..=defs.len() {
        match defs.get(x).with_context(|| format!("{x} is never set"))?[..] {
            [v] => return Ok(sum + v.parse::<i64>()?),
            [y, op, v] => {
                sum += v.parse::<i64>()? * if op == "-" { -1 } else { 1 };
                x = y;
            }
            _ => break,
        }
    }
    anyhow::bail!("the chain never ends")
}

/// Python's rules: `not` binds tighter than `and`, and `and` tighter than `or`.
fn boolean(text: &str) -> Option<bool> {
    fn or(t: &mut &[&str]) -> Option<bool> {
        let mut v = and(t)?;
        while t.first() == Some(&"or") {
            *t = &t[1..];
            v |= and(t)?;
        }
        Some(v)
    }
    fn and(t: &mut &[&str]) -> Option<bool> {
        let mut v = not(t)?;
        while t.first() == Some(&"and") {
            *t = &t[1..];
            v &= not(t)?;
        }
        Some(v)
    }
    fn not(t: &mut &[&str]) -> Option<bool> {
        let (first, rest) = t.split_first()?;
        *t = rest;
        match *first {
            "not" => not(t).map(|v| !v),
            "True" => Some(true),
            "False" => Some(false),
            "(" => {
                let v = or(t)?;
                *t = t.strip_prefix(&[")"])?;
                Some(v)
            }
            _ => None,
        }
    }
    let spaced = text.replace('(', " ( ").replace(')', " ) ");
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let mut t = &words[..];
    or(&mut t).filter(|_| t.is_empty())
}

/// The brackets that close a sequence, or `None` when it is already wrong.
fn closing(open: &str) -> Option<String> {
    let mut stack = vec![];
    for c in open.chars().filter(|c| !c.is_whitespace()) {
        match "([{<".find(c) {
            Some(i) => stack.push(&")]}>"[i..i + 1]),
            None if stack.pop()?.starts_with(c) => {}
            None => return None,
        }
    }
    Some(stack.into_iter().rev().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(message: &str) -> String {
        Puzzle::find(message).expect("a puzzle").solve(&|| true).expect("a checked answer").markdown
    }

    #[test]
    fn solves_what_it_finds() {
        assert!(solve("Solve this maze:\n#######\n#S  # #\n# # # #\n# #   #\n# ### #\n#    G#\n#######").contains("**8 steps**"));
        assert!(solve("#####\n#S.G#\n#####").contains("**2 steps**"), "a maze that is not square");
        assert!(solve("Solve the Tower of Hanoi with 5 disks").contains("**31 moves**"));
        assert!(solve("Solve checker jumping with 3 checkers").contains("**15 moves**"));
        assert!(solve("What is the parity of 0110101?").contains("**0**"));
        assert!(solve("0>1 1>2 2>3 5>0 ? 0 3").contains("**3 edges**"));
        assert!(solve("0>1 2>3 ? 0 3").contains("no path"));
        assert!(solve("x3 = 7; x5 = x3 + 4; x9 = x5 - 2; ? x9").contains("**9**"));
        assert!(solve("not (True and False) or False").contains("**True**"));
        assert!(solve("Close the brackets: [ { [ ( ) ] }").contains(']'));
    }

    #[test]
    fn leaves_other_messages_alone() {
        for m in [
            "Write a Python program that solves the Tower of Hanoi with 5 disks",
            "How many moves does the Tower of Hanoi with 5 disks need?",
            "Solve the Tower of Hanoi with 3 disks from peg A to peg B",
            "Is it True that cats sleep a lot and dogs do not?",
            "# Title\n## Section\nSome Markdown",
            "What is 12 + 30?",
            "",
        ] {
            assert_eq!(Puzzle::find(m), None, "{m}");
        }
    }

    #[test]
    fn rejects_wrong_answers() {
        assert!(Puzzle::Hanoi(1).check("moves = [[1, 0, 1]]").is_err());
        assert!(Puzzle::Parity("1".into()).check("0").is_err());
        let maze = Puzzle::find("####\n#SG#\n#  #\n####").unwrap();
        assert!(maze.check("####\n#SG#\n#  #\n####").is_ok());
        assert!(maze.check("####\n#SG#\n#oo#\n####").is_err());
        let Some(Puzzle::Maze(rows, _)) = Puzzle::find("#####\n#S#G#\n#####") else { panic!() };
        assert!(check_maze(&rows, &rows.join("\n")).is_err(), "no path");
    }
}
