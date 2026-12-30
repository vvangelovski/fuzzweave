"""Fixed-size dense inference code generation, external inputs in axis order."""

from struct import pack, unpack

from .core import Model
from .runtime import export_python


def export(model: Model, *, target: str, precision: int = 64) -> str:
    if target == "python" and precision == 64:
        return export_python(model)
    if target not in ("c", "rust") or precision not in (32, 64):
        raise ValueError("unsupported target or precision")
    d = len(model.axes)
    if d > 12:
        raise ValueError("too many active corners")

    def number(x: float) -> float:
        return float(unpack("f", pack("f", x))[0]) if precision == 32 else x

    def literals(xs: tuple[float, ...]) -> str:
        return ",".join(str(number(x)) for x in xs)

    knots = tuple(v for a in model.axes for v in a.knots)
    sizes = [len(a.knots) for a in model.axes]
    sizes_text = ",".join(map(str, sizes))
    for axis in model.axes:
        grid = list(map(number, axis.knots))
        if len(set(grid)) != len(grid):
            raise ValueError("precision collapses adjacent knots")
        for i in range(1, len(grid)):
            number(grid[i] - grid[i - 1])
    if target == "c":
        kind = "float" if precision == 32 else "double"
        return f"""#include <math.h>
#include <stddef.h>
typedef {kind} fw_real;
fw_real fw_predict(const fw_real *x) {{
    static const fw_real z[] = {{{literals(model.values)}}};
    static const fw_real g[] = {{{literals(knots)}}};
    static const size_t n[] = {{{sizes_text}}};
    size_t low[{d}], offset = 0;
    fw_real t[{d}], result = 0;
    for (size_t j=0;j<{d};j++) {{
        if (!isfinite(x[j])) return NAN;
        size_t i=0;
        while (i+2<n[j] && x[j]>=g[offset+i+1]) ++i;
        fw_real a=g[offset+i], b=g[offset+i+1];
        t[j]=x[j]<=a?0:x[j]>=b?1:(x[j]-a)/(b-a);
        low[j]=i;
        offset+=n[j];
    }}
    for (size_t mask=0;mask<{1 << d};mask++) {{
        fw_real weight=1;
        size_t index=0;
        for (size_t j=0;j<{d};j++) {{
            size_t bit=(mask>>j)&1;
            index=index*n[j]+low[j]+bit;
            weight*=bit?t[j]:1-t[j];
        }}
        result+=weight*z[index];
    }}
    return result;
}}
"""
    return f"""#![no_std]
pub type Real = f{precision};
pub fn predict(x: &[Real; {d}]) -> Real {{
    const Z: [Real; {len(model.values)}] = [{literals(model.values)}];
    const G: [Real; {len(knots)}] = [{literals(knots)}];
    const N: [usize; {d}] = [{sizes_text}];
    let mut offset=0;
    let mut low=[0usize;{d}];
    let mut t=[0.0;{d}];
    for j in 0..{d} {{
        if !x[j].is_finite() {{return Real::NAN;}}
        let mut i=0;
        while i+2<N[j] && x[j]>=G[offset+i+1] {{i+=1;}}
        let a=G[offset+i];
        let b=G[offset+i+1];
        t[j]=if x[j]<=a {{0.0}} else if x[j]>=b {{1.0}} else {{(x[j]-a)/(b-a)}};
        low[j]=i;
        offset+=N[j];
    }}
    let mut result=0.0;
    for mask in 0usize..{1 << d} {{
        let mut weight=1.0;
        let mut index=0usize;
        for j in 0..{d} {{
            let bit=(mask>>j)&1;
            index=index*N[j]+low[j]+bit;
            weight*=if bit==1 {{t[j]}} else {{1.0-t[j]}};
        }}
        result+=weight*Z[index];
    }}
    result
}}
"""
