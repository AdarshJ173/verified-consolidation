//! Memory index: per-key margins, interference sketches, risk ranking.
//! Mirrors `vcon/memory.py` (`PyMemoryIndex`).

use std::collections::HashMap;

/// Dot product with 8 independent accumulators so LLVM can vectorise it.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for j in 0..8 {
            lanes[j] += x[j] * y[j];
        }
    }
    let mut s: f32 = lanes.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

pub struct MemoryIndex {
    dim: usize,
    ids: HashMap<String, usize>,
    keys: Vec<String>,
    margin: Vec<f32>,
    t: Vec<i64>,
    measured: Vec<bool>,
    has_sketch: Vec<bool>,
    acc: Vec<f32>,
    z: Vec<f32>, // row-major n x dim
}

impl MemoryIndex {
    pub fn new(dim: usize) -> Self {
        MemoryIndex {
            dim,
            ids: HashMap::new(),
            keys: vec![],
            margin: vec![],
            t: vec![],
            measured: vec![],
            has_sketch: vec![],
            acc: vec![],
            z: vec![],
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn add(&mut self, key: &str) -> usize {
        if let Some(&i) = self.ids.get(key) {
            return i;
        }
        let i = self.keys.len();
        self.ids.insert(key.to_string(), i);
        self.keys.push(key.to_string());
        self.margin.push(0.0);
        self.t.push(0);
        self.measured.push(false);
        self.has_sketch.push(false);
        self.acc.push(0.0);
        self.z.extend(std::iter::repeat(0.0).take(self.dim));
        i
    }

    pub fn observe(&mut self, key: &str, margin: f32, t: i64, sketch: Option<&[f32]>) -> Result<(), String> {
        let i = self.add(key);
        self.margin[i] = margin;
        self.t[i] = t;
        self.measured[i] = true;
        self.acc[i] = 0.0;
        if let Some(s) = sketch {
            if self.dim == 0 {
                return Err("index created with dim=0 cannot store sketches".into());
            }
            if s.len() != self.dim {
                return Err(format!("sketch has dim {}, index has {}", s.len(), self.dim));
            }
            self.z[i * self.dim..(i + 1) * self.dim].copy_from_slice(s);
            self.has_sketch[i] = true;
        }
        Ok(())
    }

    /// acc_k += <z_k, u> for every sketched key. O(N·d), auto-vectorised.
    pub fn apply_update(&mut self, u: &[f32]) -> Result<(), String> {
        if self.dim == 0 || self.keys.is_empty() {
            return Ok(());
        }
        if u.len() != self.dim {
            return Err(format!("update has dim {}, index has {}", u.len(), self.dim));
        }
        let d = self.dim;
        let n = self.keys.len();
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);
        // below ~64k rows the thread spawn costs more than it saves
        let threads = if n * d < (1 << 16) { 1 } else { threads.min(n) };
        let rows_per = n.div_ceil(threads);
        let z = &self.z;
        let has = &self.has_sketch;
        std::thread::scope(|s| {
            for (c, acc_chunk) in self.acc.chunks_mut(rows_per).enumerate() {
                s.spawn(move || {
                    let base = c * rows_per;
                    for (j, a) in acc_chunk.iter_mut().enumerate() {
                        let i = base + j;
                        if has[i] {
                            *a += dot(&z[i * d..(i + 1) * d], u);
                        }
                    }
                });
            }
        });
        Ok(())
    }

    pub fn predicted(&self, key: &str, now: i64, drift: f64) -> f64 {
        match self.ids.get(key) {
            Some(&i) if self.measured[i] => {
                if self.has_sketch[i] {
                    (self.margin[i] + self.acc[i]) as f64
                } else {
                    self.margin[i] as f64 - drift * (now - self.t[i]) as f64
                }
            }
            _ => 0.0,
        }
    }

    pub fn risk(&self, key: &str, now: i64, drift: f64, temperature: f64) -> f64 {
        let z = (-self.predicted(key, now, drift) / temperature).clamp(-30.0, 30.0);
        1.0 / (1.0 + (-z).exp())
    }

    pub fn last_measured(&self, key: &str) -> i64 {
        match self.ids.get(key) {
            Some(&i) if self.measured[i] => self.t[i],
            _ => -1,
        }
    }

    /// The `k` riskiest of `keys`; ties broken by older measurement, then insertion order.
    pub fn top_risk(&self, keys: &[String], k: usize, now: i64, drift: f64, temperature: f64) -> Vec<String> {
        let mut scored: Vec<(i64, i64, i64, &String)> = keys
            .iter()
            .map(|key| {
                let r = (self.risk(key, now, drift, temperature) * 1e9).round() as i64;
                let id = self.ids.get(key.as_str()).map(|&i| i as i64).unwrap_or(-1);
                (-r, self.last_measured(key), id, key)
            })
            .collect();
        let k = k.min(scored.len());
        if k == 0 {
            return vec![];
        }
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, |a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
        scored.into_iter().map(|x| x.3.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_drift_and_ranking() {
        let mut m = MemoryIndex::new(2);
        m.observe("a", 1.0, 0, Some(&[1.0, 0.0])).unwrap();
        m.observe("b", 1.0, 0, Some(&[0.0, 1.0])).unwrap();
        m.observe("c", 0.5, 0, None).unwrap();
        m.apply_update(&[-2.0, 0.5]).unwrap();
        assert!((m.predicted("a", 1, 0.0) + 1.0).abs() < 1e-6);
        assert!((m.predicted("b", 1, 0.0) - 1.5).abs() < 1e-6);
        assert!((m.predicted("c", 3, 0.1) - 0.2).abs() < 1e-6);
        let keys: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        assert_eq!(m.top_risk(&keys, 2, 3, 0.1, 1.0), vec!["a".to_string(), "d".to_string()]);
    }
}
