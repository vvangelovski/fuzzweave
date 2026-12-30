mod linear;
#[pyfunction]
fn predict1(g: Vec<f64>, z: Vec<f64>, rows: Vec<f64>) -> PyResult<Vec<f64>> {
    linear::predict(&g, &z, &rows).ok_or_else(|| PyValueError::new_err("invalid linear data"))
}
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn cell(g: &[f64], x: f64) -> (usize, f64) {
    let i = g
        .partition_point(|&v| v <= x)
        .saturating_sub(1)
        .min(g.len() - 2);
    (i, (x.clamp(g[i], g[i + 1]) - g[i]) / (g[i + 1] - g[i]))
}

#[pyfunction]
fn predict2(
    py: Python<'_>,
    a: Vec<f64>,
    b: Vec<f64>,
    z: Vec<f64>,
    rows: Vec<(f64, f64)>,
) -> PyResult<Vec<f64>> {
    for g in [&a, &b] {
        if g.len() < 2
            || g.windows(2)
                .any(|w| w[0] >= w[1] || !(w[1] - w[0]).is_finite())
        {
            return Err(PyValueError::new_err("invalid grid"));
        }
    }
    if a.len().checked_mul(b.len()) != Some(z.len())
        || z.iter().any(|v| !v.is_finite())
        || rows.iter().any(|(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err(PyValueError::new_err("bad values or dimensions"));
    }
    Ok(py.detach(move || {
        rows.into_iter()
            .map(|(x, y)| {
                let (i, u) = cell(&a, x);
                let (j, v) = cell(&b, y);
                let n = b.len();
                let k = i * n + j;
                (1. - u) * ((1. - v) * z[k] + v * z[k + 1])
                    + u * ((1. - v) * z[k + n] + v * z[k + n + 1])
            })
            .collect()
    }))
}
#[pymodule(gil_used = false)]
fn fuzzweave_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(predict1, m)?)?;
    m.add_function(wrap_pyfunction!(predict2, m)?)?;
    Ok(())
}
