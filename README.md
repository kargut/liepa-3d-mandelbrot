# liepa-3d-mandelbrot
Python experiments with 3D Mandelbrot-style squaring rules, and the water colors and ripple rings they produce. Code for a dev.to series.

![The 3D set as a solid body with a quarter cut out](python/output/mandel3d_solid.png)

## The posts

The drafts of the series are in `posts/`. Each one names the scripts behind its pictures and numbers.

| # | Post | Scripts |
|---|---|---|
| 1 | [Why there is no 3D Mandelbrot set, and what happens when you build one anyway](posts/01-why-there-is-no-3d-mandelbrot-set.md) | `mandel3d_slices.py`, `mandel3d_solid.py`, `mandel3d_spheres.py` |
| 2 | [Measuring how good a 3D squaring rule is](posts/02-measuring-a-3d-squaring-rule.md) | `mandel3d_checks.py`, `mandel3d_options.py`, `mandel3d_zoom.py`, `mandel3d_yz_compare.py` |
| 3 | [Water colors and paddle ripples from a 3D fractal](posts/03-water-colors-and-paddle-ripples.md) | `mandel3d_water.py`, `mandel3d_ripple.py`, `mandel3d_ripple_gif.py` |

## The idea in short

- A point is three numbers `(a, b, c)`. The units are `x`, `y`, `z`, and `x` plays the role of 1.
- A rule is a multiplication table: the values of `y²`, `z²` and `yz`.
- The iteration is `p → p² + c`, starting from `(0, 0, 0)`. It needs only squaring, addition and a length.
- No table behaves like the complex numbers in 3D. This is proven. The posts measure how close a table can get.

The rule the series settles on is `y² = −x`, `z² = −x − 0.3y`, `yz = 0.15z`:

```python
T = 0.3
a, b, c = (a*a - b*b - c*c + c1,
           2*a*b - T*c*c + c2,
           2*a*c + T*b*c + c3)
```

## Run

The scripts need Python 3 with `numpy` and `matplotlib`. The animation script also needs `pillow`.

    pip install numpy matplotlib pillow
    python python/mandel3d_water.py

- Each script saves its picture into `python/output/` and then opens it in a window.
- Each script stands alone. No script imports another.
- The settings are at the top of each script, in capitals.
- Each script took 2 to 7 seconds on a two-core machine.

## The scripts

| Script | Rule | What it shows |
|---|---|---|
| `mandel3d_slices.py` | `z² = −y`, `yz = α·y + β·z` | Three flat slices for four `(α, β)` pairs |
| `mandel3d_spheres.py` | same, plain and rescaled | Spheres of points `c` at four radii, colored by escape time |
| `mandel3d_solid.py` | `z² = −x − t·y`, `yz = (t/2)·z` | The set as a solid body with a quarter cut out, `t = 0` and `t = 0.3` |
| `mandel3d_checks.py` | any table | Length ratio, band, angle score, allowed `yz` ranges. Prints numbers only. |
| `mandel3d_options.py` | `z² = −x − t·y`, `yz = 0` | Length and angle figures, then three slices, for `t` = 0, 0.1, 0.3, 1 |
| `mandel3d_zoom.py` | `z² = −x − t·y`, `yz = 0` | Zoom from ×1 to ×1500 into one spot, `t = 0.3` against `t = 0` |
| `mandel3d_yz_compare.py` | `z² = −x − 0.3y`, `yz = β·z` | The same cross-section with `yz = 0` and `yz = 0.15z` |
| `mandel3d_water.py` | `z² = −x − 0.3y`, `yz = 0.15z` | Three views in the water palette, with smooth coloring |
| `mandel3d_ripple.py` | same | Fourteen cross-sections as `c1` slides from 0.42 to −1.25 |
| `mandel3d_ripple_gif.py` | same | The ring as an animation, `c1` from 0.46 to 0.24 |

To try another rule, change the three lines inside the loop of a script. To measure it, add one line to `mandel3d_checks.py`:

```python
report("my rule", -X - 0.3 * Y, 0.15 * Z)   # z² and yz as vectors
```

## Limits

- The zoom test covers one location and one value of `t`.
- The result "no table scores below 2 on angles" comes from a numerical search, not a proof.
- "Inside the set" always means "did not escape within the iteration limit".
- This is a known kind of experiment. The Mandelbulb is the famous relative, and it is not a multiplication table.

## AI disclosure

The exploration was done in a long conversation with Claude, an AI assistant. It ran the calculations, wrote the scripts and helped draft the posts. The questions, the direction and the choices are the author's.

## License

MIT. See [LICENSE](LICENSE).
