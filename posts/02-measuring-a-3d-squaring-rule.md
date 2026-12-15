---
title: "Measuring how good a 3D squaring rule is"
published: false
description: "Three tests for 3D Mandelbrot-style rules: a length band borrowed from the regular solids, an angle score, and a zoom. Then one rule to keep."
tags: python, math, fractals, showdev
series: "3D Mandelbrot experiments"
---

The first post ended with a trade-off. One multiplication table squares lengths exactly, and its 3D Mandelbrot set is the classic set spun around an axis. Every other table gives new shapes and breaks the length rule.

"Breaks" is not a number. To choose a rule I needed measurements. This post has three of them, and one rule at the end.

All code is in the repository: [kargut/liepa-3d-mandelbrot](https://github.com/kargut/liepa-3d-mandelbrot).

## The family with a dial

The exact table is `y² = −x`, `z² = −x`, `yz = 0`. My first table had `z² = −y`. The family between them has one dial, `t`:

```
z² = −x − t·y
```

At `t = 0` it is the exact rule. With `yz = 0`, one step of the iteration is:

```python
a, b, c = (a*a - b*b - c*c + c1,
           2*a*b - t*c*c + c2,
           2*a*c + c3)
```

Here `(a, b, c)` is the point and `(c1, c2, c3)` is the constant. The set is every constant whose sequence never escapes.

## Test 1: the length band

The exact rule turns a vector of length 1 into a vector of length 1. A bent rule returns something between a shortest and a longest value. The ratio longest / shortest is the width of its band.

How wide is acceptable? I borrowed three reference widths from the regular solids. Draw the largest sphere inside a solid and the smallest sphere around it. The ratio of the two radii is:

| Solid | Outer radius / inner radius |
|---|---|
| Tetrahedron | 3 |
| Cube, octahedron | 1.73 |
| Dodecahedron, icosahedron | 1.26 |

The measurement itself is simple: square 200,000 random vectors of length 1 and record the shortest and the longest result.

| `z²` | `yz` | Shortest | Longest | Ratio | Narrowest band |
|---|---|---|---|---|---|
| `−x` | `0` | 1.000 | 1.000 | 1.000 | all |
| `−x − 0.1y` | `0` | 0.976 | 1.026 | 1.051 | dodecahedron |
| `−x − 0.3y` | `0` | 0.933 | 1.085 | 1.163 | dodecahedron |
| `−x − y` | `0` | 0.817 | 1.414 | 1.732 | cube, on the edge |
| `−y` | `0` | 0.541 | 1.307 | 2.414 | tetrahedron |
| `−y` | `y` | 0.184 | 1.887 | 10.25 | none |

The band no longer picks one winner. It sorts the rules by quality.

### The yz that repairs most of the damage

`yz = 0` is not the best choice once `t` is not zero. The best choice is:

```
yz = (t/2)·z
```

With it, the squared length of the result has a closed form:

```
|p²|² = |p|⁴ + t²·c²·(b² + c²)
```

The square is never too short. It is at most `√(1 + t²)` times too long.

| `z²` | `yz` | Shortest | Longest | Ratio |
|---|---|---|---|---|
| `−x − 0.1y` | `0.05z` | 1.000 | 1.005 | 1.005 |
| `−x − 0.3y` | `0.15z` | 1.000 | 1.044 | 1.044 |
| `−x − y` | `0.5z` | 1.000 | 1.414 | 1.414 |

There is a practical bonus. When the square is never too short, the classic escape radius of 2 is valid again. With a looser rule the safe radius grows. For `z² = −y` it is about 3.1.

## Test 2: the angle score

Length is half of what makes complex squaring special. The other half is angles: a small circle around a point is mapped to a small circle, not to an ellipse. That is why the 2D set has fine detail in every direction.

The score: at each point, divide the largest stretch of the squaring map by the smallest stretch. A score of 1 means angles are preserved. I took the median over 40,000 random directions.

| `t` | `yz = 0` | `yz = (t/2)·z` |
|---|---|---|
| 0 | 2.01 | 2.01 |
| 0.1 | 2.03 | 2.01 |
| 0.3 | 2.09 | 2.03 |
| 1 | 2.52 | 2.27 |
| 2 | 3.53 | 2.94 |

Three results:

- **`t = 0` is the best value.** The score only gets worse as `t` grows.
- **Even the exact rule scores 2.** Squaring lengths correctly does not preserve angles. For a vector at angle θ from the `x` axis the score is `1/|cos θ|`.
- **No table did better.** An optimizer that varied the whole table from 13 starting points found nothing below 2. This is a numerical search, not a proof.

For comparison, the same score for three kinds of rule:

| Rule | Median score | Directions with a score under 1.5 |
|---|---|---|
| Best table (`t = 0`) | 2.00 | 33% |
| Angle doubling (the Mandelbulb idea, power 2) | 1.44 | 53% |
| Complex squaring in 2D | 1.00 | 100% |

A score of 2 means every step stretches one direction twice as much as another. Repeated many times, that draws detail out into streaks. The zoom test shows exactly this.

## Test 3: the zoom

A fractal shows new structure when you zoom in. A smooth shape gets simpler. So I zoomed.

- Rule: `z² = −x − 0.3y`, `yz = 0`
- Cut: the cross-section at `c1 = −0.5`
- Zoom: from ×1 to ×1500, at one spot on the rim
- Comparison: the exact rule, `t = 0`, in the same windows

![Zoom from x1 to x1500, t = 0.3 in the top row and t = 0 in the bottom row](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_zoom.png)

Cream is inside the set. Orange escapes slowly. Purple escapes fast.

- **Top row, `t = 0.3`:** new structure at every level. A thin island appears at ×56. It is a long needle at ×225. At ×1500 its tip splits into finer needles.
- **Bottom row, `t = 0`:** clean parallel bands and nothing else. From ×56 on there are no inside points at all.
- **Everything in the top row is elongated.** There are needles and streaks. There are no bulbs and no small copies of the set.

So the bent rule is more than a bent copy of the spun set. Its detail is real, and it is one-directional. The angle score predicted that.

The limits of this test: one location, one value of `t`, and at most 2,500 iterations. "Inside" means "did not escape within the limit".

## The trade-off in one picture

The `yz` that fits the length band best also removes most of the new structure:

![The same cross-section with yz = 0 and with yz = 0.15z](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_yz_compare.png)

- **Top row, `yz = 0`:** broken streaks and needle islands at the rim.
- **Bottom row, `yz = 0.15z`:** clean rings again, close to the spun set. The outline is still not a perfect disc.

This is the pattern of the whole study. Each step toward exact lengths is a step back toward the classic set.

## The rule I kept

`z² = −x − 0.3y` with `yz = 0.15z`:

```python
t = 0.3
a, b, c = (a*a - b*b - c*c + c1,
           2*a*b - t*c*c + c2,
           2*a*c + t*b*c + c3)
```

The reasons:

- Lengths are squared to within 4.4%, and never come out too short.
- The escape radius 2 is valid.
- The angle score is 2.03, next to the best possible 2.00 for a table.
- The set is not the spun set. Its outline has lobes and a clear asymmetry.

It is the calm choice. For rougher texture, move `yz` from `0.15z` toward `0`.

## Run it yourself

```
pip install numpy matplotlib
python python/mandel3d_checks.py
python python/mandel3d_options.py
python python/mandel3d_zoom.py
python python/mandel3d_yz_compare.py
```

`mandel3d_checks.py` prints every number in this post. To test your own table, add one line:

```python
report("my rule", -X - 0.3 * Y, 0.15 * Z)   # z² and yz as vectors
```

The next post puts the rule to work: water colors and the ring a paddle leaves behind.

What would you measure to compare two fractal formulas? Is there a better test than length, angle and zoom?

---

*AI disclosure: I explored these questions in a long conversation with Claude, an AI assistant. It ran the calculations, wrote the scripts and helped draft this text. The questions, the direction and the choices are mine.*
