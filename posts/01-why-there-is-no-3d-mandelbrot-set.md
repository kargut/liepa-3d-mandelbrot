---
title: "Why there is no 3D Mandelbrot set, and what happens when you build one anyway"
published: false
description: "I tried to extend the Mandelbrot formula to 3D with a multiplication table and plain Python. One test forced me straight back to a known dead end."
tags: python, math, fractals, showdev
series: "3D Mandelbrot experiments"
cover_image: https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_solid.png
---

Everyone who draws the Mandelbrot set hits the same question: where is the 3D version?

The formula is one line. The 2D picture has detail at every zoom level. One more dimension looks like a small step. It is not a small step. This post shows why, with three numbers per point and plain Python.

All code is in the repository: [kargut/liepa-3d-mandelbrot](https://github.com/kargut/liepa-3d-mandelbrot).

## The 2D formula without complex numbers

The Mandelbrot iteration is `z → z² + c`, starting from 0. A point `c` belongs to the set when the sequence never escapes.

Complex numbers are not required to compute it. Two units and three rules are enough:

- `x` plays the role of 1: `x·x = x` and `x·y = y`
- `y` plays the role of i: `y·y = −x`

A point is `a·x + b·y`. Squaring it with these rules gives `(a² − b²)·x + (2ab)·y`. One step of the iteration is two lines:

```python
a, b = a*a - b*b + c1, 2*a*b + c2
```

Squaring has a geometric meaning: it doubles the angle of the vector and squares its length. Example: `2 + 3i` has angle 56.3° and length √13. Its square, `−5 + 12i`, has angle 112.6° and length 13.

## Adding a third unit

A third unit `z` needs two new rules: what is `z·z`, and what is `y·z`?

My first guess continued the pattern. If `y² = −x`, then `z² = −y`. For `y·z` I allowed any vector in the y–z plane: `yz = α·y + β·z`.

The general square of `(a, b, c)` is:

```
(a·x + b·y + c·z)² = a²·x + b²·y² + c²·z² + 2ab·y + 2ac·z + 2bc·yz
```

With my first table, one step becomes three lines:

```python
a, b, c = (a*a - b*b + c1,
           2*a*b - c*c + 2*b*c*alpha + c2,
           2*a*c + 2*b*c*beta + c3)
```

This works as an iteration for one reason: the Mandelbrot formula needs only squaring, addition and a length. It never multiplies two different vectors. It never divides. Any table that defines a square is allowed.

Here are three flat slices through the 3D result, for four choices of `(α, β)`:

![Slices of the first table for four choices of alpha and beta](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_slices.png)

Two things are visible:

- The shapes are Mandelbrot-like, and the classic set sits in the plane `c3 = 0`. A third coordinate that starts at 0 stays 0.
- `α` controls the symmetry. The rows with `α = 0` are mirror-symmetric in `c3`. The others are skewed.

So far, so good. Then I ran one test.

## The length test

In 2D, squaring a vector squares its length. I demanded the same in 3D.

**Test vector `x + z`.** Its length is √2, so its square must have length 2. With `z² = −y`:

```
(x + z)² = x + 2z − y = (1, −1, 2)    length √6 ≈ 2.45
```

The product `yz` does not appear, so no choice of `yz` repairs this. The only fix is `z² = −x`. Then `(x + z)² = 2z`, with length 2.

**Test vector `y + z`.** Also length √2:

```
(y + z)² = −2x + 2·yz
```

The part `−2x` already has length 2. So `yz` must be 0.

The test leaves exactly one table: `y² = −x`, `z² = −x`, `yz = 0`.

```python
a, b, c = (a*a - b*b - c*c + c1,
           2*a*b + c2,
           2*a*c + c3)
```

This rule squares every length exactly. It is also a known rule: quaternion squaring with one component left out.

The price is the picture. The two "imaginary" parts `b` and `c` are scaled by the same factor `2a`. The iteration never leaves one flat plane, and inside that plane it is ordinary complex squaring. The 3D set is the classic set spun around its axis, like a shape turned on a lathe.

![The 3D set as a solid body with a quarter cut out](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_solid.png)

The left picture is that spun set, with a quarter cut out. Both flat faces are halves of the classic Mandelbrot set. The bulbs of the 2D set have become rings around the body. There is no new detail: every slice through the axis is the same 2D picture.

## Why 3D cannot work

The length test did not fail by accident. There is a short proof.

Suppose `y² = −x`, `z² = −x`, and `yz` is some vector inside the 3D space:

```
yz = p·x + q·y + r·z
```

Multiply both sides by `y`, and assume brackets can be moved, as with ordinary numbers.

- Left side: `y·(yz) = (y·y)·z = −z`
- Right side: `p·y − q·x + r·(yz)`, and substituting `yz` again gives `(rp − q)·x + (p + rq)·y + r²·z`

Compare the `z` parts: `r² = −1`. But `r` is a real number. The product `yz` cannot live inside the 3D space. It needs a fourth direction.

William Rowan Hamilton spent years on this problem. In a letter he recalled his children asking every morning in October 1843 whether he could multiply triplets, and his answer: "No, I can only add and subtract them." On 16 October 1843 he found the way out: four dimensions, the quaternions. ([History of quaternions](https://en.wikipedia.org/wiki/History_of_quaternions))

The general result is strict. Number systems in which lengths multiply exist only in dimensions 1, 2, 4 and 8.

There is also a way to see it without algebra. A complex number does two jobs: it is a point in the plane, and it is an action on the plane (rotate and scale). Both jobs need two numbers. In 3D a point needs three numbers, but rotate-and-scale needs four. The objects that multiply well are the actions, and in 3D there are more actions than points.

## What others did

This is a known kind of experiment, and the famous answer is not a multiplication table.

- Rudy Rucker worked on a 3D Mandelbrot in 1988 with spherical coordinates: square the radius, double both angles. ([In Search of the Mandelbulb](https://www.rudyrucker.com/blog/2009/09/15/in-search-of-the-mandelbulb/))
- Daniel White published a formula of that type in 2007.
- In 2009 Paul Nylander raised it to the 8th power. The result is the Mandelbulb. ([Mandelbulb](https://en.wikipedia.org/wiki/Mandelbulb))

The Mandelbulb gives up on the table and works on angles directly. White himself said it still has "whipped cream" sections without detail.

My tables are a small variation on an old theme. I have not seen this exact family named anywhere, and I do not claim it is new mathematics.

## Where this leaves me

There are two options, and each gives something up:

| Rule | Lengths squared exactly | Result |
|---|---|---|
| `z² = −x`, `yz = 0` | Yes | The classic set spun around an axis |
| `z² = −y`, `yz = α·y + β·z` | No | New shapes, with stretched regions |

The interesting ground is between them. The next post measures how far a rule is from the exact one, and finds a middle rule: `z² = −x − t·y`, with a dial `t`. The right picture above is a preview at `t = 0.3`.

## Run it yourself

```
pip install numpy matplotlib
python python/mandel3d_slices.py
python python/mandel3d_solid.py
```

Each script is standalone. The rule is the three lines inside its loop.

Have you tried to build a 3D Mandelbrot from a multiplication table? Which rule did you end up with?

---

*AI disclosure: I explored these questions in a long conversation with Claude, an AI assistant. It ran the calculations, wrote the scripts and helped draft this text. The questions, the direction and the choices are mine.*
