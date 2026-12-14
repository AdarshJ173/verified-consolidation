//! Append-only, hash-chained, time-indexed ledger. Mirrors `vcon/ledger.py`.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, Write};

pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

pub type Key = (String, String);

/// Python's `str.split()` treats U+001C..U+001F as whitespace; Rust's does not.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Canonical form for exact-match comparison. Identical to `vcon.ledger.normalize`.
pub fn normalize(value: &str) -> String {
    let lower = value.to_lowercase();
    let mut v = lower.split(is_py_space).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
    while let Some(c) = v.chars().last() {
        if ".!?,;:".contains(c) {
            v.pop();
            let trimmed = v.trim_end_matches(is_py_space).len();
            v.truncate(trimmed);
        } else {
            break;
        }
    }
    v
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub t: i64,
    pub subject: String,
    pub relation: String,
    pub value: String,
    pub source: String,
}

/// JSON string escaping identical to Python `json.dumps(..., ensure_ascii=False)`.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Event {
    pub fn key(&self) -> Key {
        (self.subject.clone(), self.relation.clone())
    }

    /// Canonical JSON (sorted keys, no spaces) — the hashed representation.
    pub fn canonical(&self) -> String {
        format!(
            "{{\"relation\":{},\"source\":{},\"subject\":{},\"t\":{},\"value\":{}}}",
            json_str(&self.relation),
            json_str(&self.source),
            json_str(&self.subject),
            self.t,
            json_str(&self.value)
        )
    }
}

pub fn chain_hash(prev: &str, e: &Event) -> String {
    let mut h = Sha256::new();
    h.update(prev.as_bytes());
    h.update(b"\n");
    h.update(e.canonical().as_bytes());
    hex(&h.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{:02x}", b);
    }
    s
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Correct,
    Stale,
    Wrong,
    Unknown,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Correct => "correct",
            Verdict::Stale => "stale",
            Verdict::Wrong => "wrong",
            Verdict::Unknown => "unknown",
        }
    }
}

#[derive(Default, Clone)]
pub struct Ledger {
    events: Vec<Event>,
    hashes: Vec<String>,
    by_key: HashMap<Key, Vec<usize>>,
    order: Vec<Key>,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn head(&self) -> &str {
        self.hashes.last().map(|s| s.as_str()).unwrap_or(GENESIS)
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }

    pub fn append(&mut self, e: Event) -> Result<String, String> {
        if let Some(last) = self.events.last() {
            if e.t < last.t {
                return Err(format!("timestamps must be non-decreasing: {} < {}", e.t, last.t));
            }
        }
        if e.value.trim().is_empty() {
            return Err("empty value".into());
        }
        let h = chain_hash(self.head(), &e);
        let k = e.key();
        let idx = self.events.len();
        match self.by_key.get_mut(&k) {
            Some(v) => v.push(idx),
            None => {
                self.by_key.insert(k.clone(), vec![idx]);
                self.order.push(k);
            }
        }
        self.events.push(e);
        self.hashes.push(h.clone());
        Ok(h)
    }

    fn visible(&self, key: &Key, t: Option<i64>) -> &[usize] {
        let idxs = match self.by_key.get(key) {
            Some(v) => v.as_slice(),
            None => return &[],
        };
        match t {
            None => idxs,
            Some(t) => {
                let n = idxs.partition_point(|&i| self.events[i].t <= t);
                &idxs[..n]
            }
        }
    }

    pub fn truth(&self, key: &Key, t: Option<i64>) -> Option<&str> {
        self.visible(key, t).last().map(|&i| self.events[i].value.as_str())
    }

    pub fn stale(&self, key: &Key, t: Option<i64>) -> Vec<String> {
        let vis = self.visible(key, t);
        let Some((&last, rest)) = vis.split_last() else { return vec![] };
        let mut seen = vec![normalize(&self.events[last].value)];
        let mut out = vec![];
        for &i in rest {
            let v = &self.events[i].value;
            let n = normalize(v);
            if !seen.contains(&n) {
                seen.push(n);
                out.push(v.clone());
            }
        }
        out
    }

    pub fn keys(&self, t: Option<i64>) -> Vec<Key> {
        match t {
            None => self.order.clone(),
            Some(t) => self
                .order
                .iter()
                .filter(|k| self.events[self.by_key[*k][0]].t <= t)
                .cloned()
                .collect(),
        }
    }

    pub fn history(&self, key: &Key) -> Vec<Event> {
        self.visible(key, None).iter().map(|&i| self.events[i].clone()).collect()
    }

    pub fn check(&self, key: &Key, answer: &str, t: Option<i64>) -> Verdict {
        let Some(truth) = self.truth(key, t) else { return Verdict::Unknown };
        let a = normalize(answer);
        if a == normalize(truth) {
            return Verdict::Correct;
        }
        if self.stale(key, t).iter().any(|s| normalize(s) == a) {
            return Verdict::Stale;
        }
        Verdict::Wrong
    }

    pub fn verify_chain(&self) -> bool {
        let mut prev = GENESIS.to_string();
        for (e, h) in self.events.iter().zip(&self.hashes) {
            let x = chain_hash(&prev, e);
            if &x != h {
                return false;
            }
            prev = x;
        }
        true
    }

    pub fn write_jsonl<W: Write>(&self, mut w: W) -> std::io::Result<()> {
        for e in &self.events {
            writeln!(
                w,
                "{{\"t\": {}, \"subject\": {}, \"relation\": {}, \"value\": {}, \"source\": {}}}",
                e.t,
                json_str(&e.subject),
                json_str(&e.relation),
                json_str(&e.value),
                json_str(&e.source)
            )?;
        }
        Ok(())
    }

    pub fn read_jsonl<R: BufRead>(r: R) -> Result<Self, String> {
        let mut led = Ledger::new();
        for (n, line) in r.lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let v: serde_json::Value =
                serde_json::from_str(&line).map_err(|e| format!("line {}: {}", n + 1, e))?;
            let s = |k: &str| -> Result<String, String> {
                match &v[k] {
                    serde_json::Value::String(s) => Ok(s.clone()),
                    serde_json::Value::Null => Ok(String::new()),
                    other => Ok(other.to_string()),
                }
            };
            let t = v["t"].as_i64().ok_or(format!("line {}: missing t", n + 1))?;
            led.append(Event {
                t,
                subject: s("subject")?,
                relation: s("relation")?,
                value: s("value")?,
                source: s("source")?,
            })?;
        }
        Ok(led)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(t: i64, s: &str, r: &str, v: &str) -> Event {
        Event { t, subject: s.into(), relation: r.into(), value: v.into(), source: String::new() }
    }

    fn make() -> Ledger {
        let mut l = Ledger::new();
        l.append(ev(0, "ana", "lives_in", "Paris")).unwrap();
        l.append(ev(1, "ben", "lives_in", "Rome")).unwrap();
        l.append(ev(2, "ana", "lives_in", "Oslo")).unwrap();
        l.append(ev(3, "ana", "lives_in", "paris.")).unwrap();
        l
    }

    #[test]
    fn truth_and_stale() {
        let l = make();
        let k = ("ana".to_string(), "lives_in".to_string());
        assert_eq!(l.truth(&k, None), Some("paris."));
        assert_eq!(l.truth(&k, Some(2)), Some("Oslo"));
        assert_eq!(l.truth(&k, Some(-1)), None);
        assert_eq!(l.stale(&k, None), vec!["Oslo".to_string()]);
        assert_eq!(l.stale(&k, Some(2)), vec!["Paris".to_string()]);
        assert_eq!(l.check(&k, " PARIS ", None), Verdict::Correct);
        assert_eq!(l.check(&k, "oslo", None), Verdict::Stale);
        assert_eq!(l.check(&k, "lima", None), Verdict::Wrong);
    }

    #[test]
    fn monotone_and_chain() {
        let mut l = make();
        assert!(l.append(ev(1, "c", "r", "v")).is_err());
        assert!(l.verify_chain());
        let mut buf = vec![];
        l.write_jsonl(&mut buf).unwrap();
        let l2 = Ledger::read_jsonl(&buf[..]).unwrap();
        assert_eq!(l2.head(), l.head());
    }

    #[test]
    fn normalize_matches_python() {
        assert_eq!(normalize("  Hello   World. "), "hello world");
        assert_eq!(normalize("A?!"), "a");
        assert_eq!(normalize("a . ."), "a");
        assert_eq!(normalize(""), "");
    }
}
