pub fn predict(g: &[f64], z: &[f64], rows: &[f64]) -> Option<Vec<f64>> {
    if g.len() < 2
        || g.len() != z.len()
        || g.windows(2)
            .any(|v| v[0] >= v[1] || !(v[1] - v[0]).is_finite())
        || z.iter().chain(rows).any(|v| !v.is_finite())
    {
        return None;
    }
    Some(
        rows.iter()
            .map(|&x| {
                let i = g
                    .partition_point(|&k| k <= x)
                    .saturating_sub(1)
                    .min(g.len() - 2);
                let t = (x.clamp(g[i], g[i + 1]) - g[i]) / (g[i + 1] - g[i]);
                (1. - t) * z[i] + t * z[i + 1]
            })
            .collect(),
    )
}
#[test]
fn endpoints() {
    assert_eq!(
        predict(&[0., 1., 3.], &[2., 0., 1.], &[-1., 0.5, 1., 2., 4.]),
        Some(vec![2., 1., 0., 0.5, 1.])
    );
    assert!(predict(&[0., 0.], &[1., 2.], &[1.]).is_none());
}
