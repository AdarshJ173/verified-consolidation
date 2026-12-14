//! Python bindings: `import vcon_core`.

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fs::File;
use std::io::{BufReader, BufWriter};

use core_lib::{Event, Ledger as CoreLedger, MemoryIndex as CoreIndex};

fn key(s: &str, r: &str) -> (String, String) {
    (s.to_string(), r.to_string())
}

#[pyclass(module = "vcon_core")]
struct Ledger {
    inner: CoreLedger,
}

#[pymethods]
impl Ledger {
    #[new]
    fn new() -> Self {
        Ledger { inner: CoreLedger::new() }
    }

    #[pyo3(signature = (t, subject, relation, value, source = String::new()))]
    fn append(&mut self, t: i64, subject: String, relation: String, value: String, source: String) -> PyResult<String> {
        self.inner
            .append(Event { t, subject, relation, value, source })
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (subject, relation, t = None))]
    fn truth(&self, subject: &str, relation: &str, t: Option<i64>) -> Option<String> {
        self.inner.truth(&key(subject, relation), t).map(|s| s.to_string())
    }

    #[pyo3(signature = (subject, relation, t = None))]
    fn stale(&self, subject: &str, relation: &str, t: Option<i64>) -> Vec<String> {
        self.inner.stale(&key(subject, relation), t)
    }

    #[pyo3(signature = (subject, relation, answer, t = None))]
    fn check(&self, subject: &str, relation: &str, answer: &str, t: Option<i64>) -> &'static str {
        self.inner.check(&key(subject, relation), answer, t).as_str()
    }

    #[pyo3(signature = (t = None))]
    fn keys(&self, t: Option<i64>) -> Vec<(String, String)> {
        self.inner.keys(t)
    }

    fn history(&self, subject: &str, relation: &str) -> Vec<(i64, String, String, String, String)> {
        self.inner
            .history(&key(subject, relation))
            .into_iter()
            .map(|e| (e.t, e.subject, e.relation, e.value, e.source))
            .collect()
    }

    fn events(&self) -> Vec<(i64, String, String, String, String)> {
        self.inner
            .events()
            .iter()
            .map(|e| (e.t, e.subject.clone(), e.relation.clone(), e.value.clone(), e.source.clone()))
            .collect()
    }

    #[getter]
    fn head(&self) -> String {
        self.inner.head().to_string()
    }

    fn verify_chain(&self) -> bool {
        self.inner.verify_chain()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn to_jsonl(&self, path: &str) -> PyResult<()> {
        let f = File::create(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.write_jsonl(BufWriter::new(f)).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn from_jsonl(path: &str) -> PyResult<Self> {
        let f = File::open(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let inner = CoreLedger::read_jsonl(BufReader::new(f)).map_err(PyValueError::new_err)?;
        Ok(Ledger { inner })
    }
}

#[pyclass(module = "vcon_core")]
struct MemoryIndex {
    inner: CoreIndex,
}

#[pymethods]
impl MemoryIndex {
    #[new]
    #[pyo3(signature = (dim = 0))]
    fn new(dim: usize) -> Self {
        MemoryIndex { inner: CoreIndex::new(dim) }
    }

    fn add(&mut self, key: &str) -> usize {
        self.inner.add(key)
    }

    #[pyo3(signature = (key, margin, t, sketch = None))]
    fn observe(&mut self, key: &str, margin: f32, t: i64, sketch: Option<PyReadonlyArray1<f32>>) -> PyResult<()> {
        match sketch {
            Some(s) => {
                let s = s.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
                self.inner.observe(key, margin, t, Some(s))
            }
            None => self.inner.observe(key, margin, t, None),
        }
        .map_err(PyValueError::new_err)
    }

    fn apply_update(&mut self, py: Python<'_>, u: PyReadonlyArray1<f32>) -> PyResult<()> {
        let u = u.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?.to_vec();
        let inner = &mut self.inner;
        py.allow_threads(|| inner.apply_update(&u)).map_err(PyValueError::new_err)
    }

    fn predicted(&self, key: &str, now: i64, drift: f64) -> f64 {
        self.inner.predicted(key, now, drift)
    }

    fn risk(&self, key: &str, now: i64, drift: f64, temperature: f64) -> f64 {
        self.inner.risk(key, now, drift, temperature)
    }

    fn top_risk(&self, keys: Vec<String>, k: usize, now: i64, drift: f64, temperature: f64) -> Vec<String> {
        self.inner.top_risk(&keys, k, now, drift, temperature)
    }

    fn last_measured(&self, key: &str) -> i64 {
        self.inner.last_measured(key)
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[pyfunction]
fn normalize(value: &str) -> String {
    core_lib::normalize(value)
}

#[pymodule]
fn vcon_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Ledger>()?;
    m.add_class::<MemoryIndex>()?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
