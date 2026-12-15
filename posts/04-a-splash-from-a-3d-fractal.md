---
title: "A splash from a 3D fractal: droplets that grow, glide and turn"
published: false
description: "The steps of a Mandelbrot-style sequence, drawn as droplets. Eight tests in plain Python, from a frozen clump to a splash that grows from one blob."
tags: python, gamedev, fractals, showdev
series: "3D Mandelbrot experiments"
---

A ripple is calm water. A splash is the opposite: it starts in one place, throws droplets out and is over in a second.

The third post found ripples in a 3D fractal. It also said that a splash needs its shape from somewhere else, because the fractal supplies color, not shape. This post looks for that shape, and finds it inside the fractal after all. It is not in the set. It is in the sequences.

This is where the tests end up:

![A splash that grows from one blob, while the view turns](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_droplets_splash_05.gif)

The rest of the post is the way there: what failed, what worked, and why.

All code is in the repository: [kargut/liepa-3d-mandelbrot](https://github.com/kargut/liepa-3d-mandelbrot).

## The idea: draw the sequence

Every picture so far colored a point `c` by one number: how many steps its sequence needs to escape. The sequence itself was thrown away.

Here the sequence is the picture. Take one point `c`, run the iteration `p → p² + c` and keep every `p`:

```python
T = 0.3
a = b = z = 0.0
droplets = []
for step in range(20):
    a, b, z = (a*a - b*b - z*z + c1,
               2*a*b - T*z*z + c2,
               2*a*z + T*b*z + c3)
    droplets.append((a, b, z))
```

Each `p` is drawn as one droplet. Early steps are big and blue. Late steps are small and white.

The rule is the one the series settled on: `y² = −x`, `z² = −x − 0.3y`, `yz = 0.15z`.

## Test 1: one point is not a splash

I expected 20 scattered droplets. The 20 points do not scatter. They land on a few places and keep returning to them.

| Where `c` is | Width of the 20 droplets |
|---|---|
| Halfway to the rim | 0.18 |
| 90% of the way | 0.79 |
| 99% of the way | 1.06 |
| Just outside the rim | 1.10 |

Halfway in, the droplets collapse into one clump. Near the rim they open out, but into a pattern of clumps, not a spray.

The second measurement: near points give nearly the same droplets. Moving `c` by 0.01 moves each droplet by 0.007 to 0.023 over the 20 steps.

That is good and bad:

- **Good:** an animation that moves `c` slowly moves every droplet smoothly.
- **Bad:** 40 neighbors of `c` draw the same droplets 40 times.

The spray appears when the neighbors are further apart. A cloud of 150 points within 0.12 of a `c` near the rim gives dense bodies with loose drops around them:

![One point per picture in the top row, a cloud of 150 points in the bottom row](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_droplets.png)

So the recipe for a still picture is: a `c` close to the rim, many points around it, and 20 steps for each point. That is 3,000 droplets, about 2,400 of them inside the picture.

## Test 2: move c

The cloud slides from the middle of the set to the rim, 0.005 per frame.

- **The dense bodies move smoothly.** Half of the droplets move less than 0.4% of the picture width per frame.
- **The loose drops jump.** Near the rim, 9.7% of the droplets move more than 2% of the width in one frame. Far from the rim it is 0.1%.
- **The jumps sit in the late steps:** 15.7% of the droplets from steps 11 to 20, against 4.5% from steps 1 to 10.

The droplets that make the picture look like spray are the same ones that jump. The rim is where the sensitivity is, and the sensitivity is the spray.

## Test 3: points outside the set

A point outside the set does the same as a point inside for a while. Then it flies off.

| Outside the rim by | Steps the droplets stay in the picture |
|---|---|
| 0.004 | more than 40 |
| 0.044 | 20 |
| 0.088 | 17 |
| 0.176 | 5 |
| 0.44 | 1 |

The way out is always short. Once a droplet leaves the picture, it is 10 units away within 3 steps.

The life of a droplet is the escape count, the same number that colors the water pictures of the third post. The pale band at the rim is the zone where droplets live long.

## Test 4: a ring instead of a ball

One change gave a different picture. The 150 points sit on a ring, not in a ball.

One step moves near points to near points. So a closed line of points is still a closed line after every step. The picture shows 20 loops where the ball gave 20 clumps.

The cleanest case is a ring around the `c1` axis that grows until it reaches the rim:

![A ring of points that grows from the center of the set, seen from above](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/python/output/mandel3d_droplets_ring_05.gif)

The rule is almost the same in every direction around that axis. A ring around the axis stays a ring around the axis, so the 20 steps draw 20 circles inside each other. They break into a pattern when the ring reaches the rim. It is the paddle ring of the third post again, drawn with droplets.

## Test 5: change the cloud, keep c

The next idea: `c` stays, and 5% of the points get a new random place in every frame.

It does not work as a splash:

- **The shape never changes.** Every frame is a new sample of the same picture.
- **Nothing travels.** A replaced point makes its 20 droplets vanish and 20 others appear elsewhere.

The result is a shimmer. It suits standing spray, such as foam at a rock. A splash is an event with a start and an end.

## Test 6: grow from 100 droplets

An event needs a start. So the animation begins with 100 droplets and adds the others until all 2,472 are there. The order decides everything.

| Order of appearing | Spread at the start | Spread at the end |
|---|---|---|
| Point after point, each with all its droplets | 27% | 29% |
| Step after step: step 1 of every point, then step 2 | 21% | 29% |

"Spread" is the distance from the middle that holds 90% of the droplets shown, as a share of the picture width.

- **Point after point only fills in.** The first 5 points already put droplets on every body. The picture gets denser, like a photo developing.
- **Step after step changes shape.** It starts as one compact blue ball, which is the cloud itself. Then the bodies appear, and each round adds smaller, paler droplets.

Step after step is the first version that reads as an event. It has two flaws: there are three bodies, and they appear in turn.

## Test 7: one body, not three

The number of bodies depends on where `c` is.

- **Three bodies:** so far `c` sat in the widest part of the set, at `c1 = −0.125`. A sequence there ends up going round three places. The first post shows where this part comes from: the bulbs of the classic Mandelbrot set become rings around the 3D body. This is one of those rings.
- **One body:** in the main body of the set a sequence settles on one place. I tested five values of `c1` between −0.45 and 0.2, and each gave one body.

The new place is `c1 = 0`, at 99% of the way from the axis to the rim. The rim is 0.635 from the axis there.

One more fix was needed. The first steps of a sequence circle in toward its place, so they show as separate blue balls. Leaving out the first 4 steps gives one loose blob that thickens and turns white in the middle.

## Test 8: out of step, gliding, turning

Three last changes:

- **Own speed.** Every point does its steps at its own speed, between 0.7 and 1.3 of the usual one. The points are then out of step with each other, and no balls appear in turn.
- **Own number of steps.** Every point gets between 12 and 28 steps. Points with few steps never reach the white late steps, so the body keeps some blue.
- **Gliding.** A new droplet starts where the droplet before it is and glides to its own place. This is the first version in which something moves.

Then the view turns by 120° during the animation. The body is not round: from above it is a narrow wedge. A turning view shows that depth.

The settings of the animation at the top of this post:

```python
dict(C1=0.0, DEPTH=0.99, SPRAY=0.12, POINTS=150, SKIP=4,
     SPEEDS=(0.7, 1.3), COUNTS=(12, 28), GLIDE=True,
     VIEW_FROM="turning", TURN=120.0,
     GROW_FRAMES=60, FRAME_MS=70)
```

It grows to 2,151 droplets in 4.2 seconds, holds and fades out.

## What this does not do

- **Nothing ends.** Every droplet stays until the whole picture fades at once. A real splash dies away from the first droplets to the last.
- **The glides are long.** The typical way of a droplet is 26% of the picture width per step.
- **It is not a simulation.** Nothing here knows about gravity, speed or water.
- **It is slow for a real splash.** A splash is over in about a second. The same settings with `GROW_FRAMES=40, FRAME_MS=35` take 1.4 seconds.
- **It is not in an engine.** Everything is Python, `matplotlib` and a GIF.
- **I chose the result by eye.** The numbers above measure smoothness and spread. They do not measure whether it looks like a splash.

## What comes next

- A life for each droplet, so the splash fades from the inside out.
- Droplets from points outside the set, which fly off on their own.
- The other experiments in the repository: waves and wave trees that pass through the color field.

## Run it yourself

```
pip install numpy matplotlib pillow
python python/mandel3d_droplets.py
python python/mandel3d_droplets_splash.py
```

The scripts behind each test:

| Test | Script |
|---|---|
| 1 | `mandel3d_droplets.py` |
| 2 | `mandel3d_droplets_gif.py`, `mandel3d_droplets_variants.py` |
| 3 | `mandel3d_droplets_outside.py` |
| 4 | `mandel3d_droplets_rings.py` |
| 5 | `mandel3d_droplets_swap.py` |
| 6 | `mandel3d_droplets_grow.py` |
| 7 | `mandel3d_droplets_one.py` |
| 8 | `mandel3d_droplets_splash.py` |

The animation scripts hold their settings in a list at the top. Add a line to the list and you get one more animation.

How do you build a splash in your projects: particles, sprites, or a simulation? And what would you do with the steps of a fractal sequence?

---

*AI disclosure: I explored these questions in a long conversation with Claude, an AI assistant. It ran the calculations, wrote the scripts and helped draft this text. The questions, the direction and the choices are mine. Two steps in this post were its suggestions: the gliding and the turning view.*
