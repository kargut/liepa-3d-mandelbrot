---
title: "Water colors and paddle ripples from a 3D fractal"
published: false
description: "A 3D Mandelbrot-style rule, a smooth escape value and a six-color palette give deep water, green shallows and white foam. One cross-section looks like the ring a paddle leaves."
tags: python, gamedev, fractals, showdev
series: "3D Mandelbrot experiments"
---

Water in a game needs three things from its colors: deep blue, green, and white foam. It needs them at every point in space, not on one flat texture that repeats.

That was my reason for this whole series. I am sketching a river for a game, and I wanted a source of "3D colors": a value for every point `(x, y, z)` that varies smoothly, has structure at several scales and never tiles. A 3D fractal is such a source.

The first two posts found and tested the rule. This post turns it into water.

All code is in the repository: [kargut/liepa-3d-mandelbrot](https://github.com/kargut/liepa-3d-mandelbrot).

## The rule

Three units `x`, `y`, `z` with `y² = −x`, `z² = −x − 0.3y` and `yz = 0.15z`. One step of the iteration `p → p² + c`:

```python
T = 0.3
a, b, c = (a*a - b*b - c*c + c1,
           2*a*b - T*c*c + c2,
           2*a*c + T*b*c + c3)
```

`(c1, c2, c3)` is the point in space being colored. The sequence starts at `(0, 0, 0)`.

## From step counts to smooth values

The usual way to color a Mandelbrot picture is the escape count: how many steps until the length passes a limit. The count is a whole number, so the picture has bands. Bands are wrong for water.

The fix is the smooth escape value. When the point escapes at step `n` with length `|p|`, and `R` is the escape radius:

```
value = n + 1 − log2( ln|p| / ln R )
```

In the code:

```python
overshoot = np.log2(0.5 * np.log(length2[gone]) / np.log(ESCAPE))
value[index[gone]] = i + 1 - overshoot
```

The correction measures how far past the limit the point landed. It assumes that each step squares the length. This is where the second post pays off: my rule squares lengths to within 4.4%, so the correction fits and the bands disappear. With a looser rule the seams stay visible.

One more step spreads the colors evenly between open water and foam:

```python
shade = np.log1p(np.maximum(value, 0)) / np.log1p(MAX_ITER)
```

## The palette

Six stops, from deep water to foam:

```python
PALETTE = [
    (0.00, "#02122b"),   # deep water
    (0.30, "#07407a"),   # blue
    (0.52, "#0f8a8c"),   # blue-green
    (0.68, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
INSIDE_COLOR = "#ffffff"   # points that never escape
```

The meaning of the scale:

- **Far from the set:** the point escapes at once. Deep blue.
- **Closer:** it takes longer. Blue-green, then green.
- **At the rim:** it escapes very slowly. Pale spray.
- **Inside the set:** it never escapes. Solid white foam.

Change `INSIDE_COLOR` to a dark blue and the foam stays only at the edges, with calm water inside.

![The rule in the water palette: a lengthwise slice, a cross-section and a close-up of the rim](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_water.png)

The close-up on the right is the part that reads most like water. The thin parallel layers look like streaks of foam on a wave face.

## The paddle ring

The middle picture above is a cross-section: the plane at one fixed value of `c1`. It shows a ring. It looked to me like the ring a paddle leaves in a river.

The resemblance has a basis. The cross-section is a set of nested rings that are almost circular, not exactly. A real ring in a current is lopsided in the same way.

Sliding `c1` plays the part of time:

![Fourteen cross-sections as c1 slides from 0.42 to -1.25](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_ripple.png)

| `c1` | What the cross-section shows |
|---|---|
| 0.45 | the first faint traces of a ring |
| 0.42 to 0.40 | a few thin rings around an open center |
| 0.38 to 0.34 | the rings merge into a band, the hole shrinks |
| 0.31 to 0.28 | the hole closes to a dot and disappears |
| 0.25 to 0.1 | a solid disc |
| −0.125 | the disc at its largest |
| −0.5 | smaller again and lopsided, with a crescent of spray |
| −0.75 | a soft glowing point |
| −1 | a second, smaller disc |
| −1.25 | a cluster of tiny rings |

The stretch from 0.45 to 0.25 is the paddle ring. As an animation, 45 frames:

![Animation of the ring from c1 = 0.46 to c1 = 0.24](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_ripple.gif)

Play it in reverse and the ring opens out instead of closing in.

## The controls

Three settings change the character of the ring:

- **`T` sets how lopsided it is.** At `T = 0` the rings are perfect circles, as on still water. Raising `T` skews them, as a current does.
- **`yz` sets how broken the rim is.** `yz = (T/2)·z` gives a clean rim. Moving toward `yz = 0` breaks it into streaks and small islands. That suits rougher water.
- **`FRAMES` and the `c1` range set the timing.** More frames between 0.46 and 0.24 give a slower, smoother ring.

## What this does not do

- **The fractal supplies color, not shape.** The forms in these pictures are rings and bulbs. A splash needs its shape from somewhere else. The fractal is then a 3D texture: a surface picks up the color of the points it passes through.
- **It is not a simulation.** Nothing here knows about waves, flow or light.
- **It is not in an engine yet.** Everything so far is Python and still pictures. The cost per pixel is a loop of up to 300 steps.

## What comes next

- Use the palette in the river itself. Each wave there is drawn as a fractal tree, so the branches can be colored by depth: trunk deep blue, finest tips white.
- Try other colorings: by the direction in which a point escapes, not only by how long it takes.
- Draw Julia sets of the same rule. Fixing `c` and varying the start gives a different 3D pattern for every `c`.

## Run it yourself

```
pip install numpy matplotlib pillow
python python/mandel3d_water.py
python python/mandel3d_ripple.py
python python/mandel3d_ripple_gif.py
```

How do you color water in your projects: textures, noise, or something stranger? And what would you use a field of 3D colors for?

---

*AI disclosure: I explored these questions in a long conversation with Claude, an AI assistant. It ran the calculations, wrote the scripts and helped draft this text. The questions, the direction and the choices are mine.*
