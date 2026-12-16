---
title: "From Python GIFs to a browser game: fly a drone through a 3D fractal by touch typing"
published: false
description: "The splash, the ring and the ripple of this series are now targets and hit effects in a playable game. What had to change to get a 3D fractal from matplotlib to 60 frames a second."
tags: gamedev, webgl, fractals, showdev
series: "3D Mandelbrot experiments"
---

A fractal in a GIF has all the time it needs. A fractal in a game has 16.7 milliseconds, and then the next frame is due.

The last two posts listed the same limit: none of this is in an engine. Now it is. The colors, the ring, the splash and the ripple are parts of a game that runs in the browser:

**[Play Liepa Drone on itch.io](https://kargut.itch.io/liepa-drone)** (free, needs a physical keyboard, tested in Chrome)

![The drone flies into a fire ring, which goes out in blue and green ripples](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/posts/images/05-fire-ring-crash.gif)

This post shows what became of each experiment, and what had to change on the way.

## The game: your keyboard is the controller

Most drone games expect a gamepad or an FPV radio. This one is flown by touch typing:

- **Columns are directions.** Each finger column moves, turns or aims the drone.
- **Rows are speeds.** The upper row is fast, the home row is normal, the lower row is slow.
- **Space fires.**
- **No key is held down.** Press L once and the drone flies forward until you press S.

There are no words to type. The skill is the same one, though: finding the right key without looking.

![The key diagram under the drone, with the pressed keys lit](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/posts/images/05-keys.png)

The course has 12 gates and 8 targets. Four targets are water: shoot them. Four are fire: crash into them.

The rules run in Rust, compiled to WebAssembly. The picture is TypeScript and Three.js.

## From experiment to game object

| Experiment | Post | In the game |
|---|---|---|
| A field of 3D colors | 3 | The pattern on the hills |
| The ring of points | 4, test 4 | The fire target |
| The splash | 4, test 8 | The water target |
| The paddle ring | 3 | The ripple after a hit |

![Top row: the ring, the splash and the ripple in Python. Bottom row: the same three in the game](https://raw.githubusercontent.com/kargut/liepa-3d-mandelbrot/main/posts/images/05-python-and-game.png)

The rule is the same in all of them: `y² = −x`, `z² = −x − 0.3y`, `yz = 0.15z`.

## The hills: compute the fractal once

The third post said that the fractal supplies color, not shape, and that a surface picks up the color of the points it passes through. The hills do exactly that. Their shape is ordinary noise. Their color comes from the fractal.

The problem is the cost. A good picture needs about 30 steps for each pixel, and 10 steps break it. So the game does not iterate the fractal for each pixel at all:

1. A worker computes a block of 1024 × 256 × 64 escape values, one byte each. That is 16 MB and takes about 3 seconds.
2. The game starts at once with plain hills.
3. When the block is ready, it becomes a 3D texture, and the pattern fades in.

The block is not a cube cut out of space. The interesting part of the set is a thin zone at the rim, so the block follows the rim. Its three directions are the angle around the axis, the place along the axis and the distance from the rim.

The height of the ground sets that distance. The foot of a hill is far from the rim and mostly dark. The top reaches the rim and gets the pale patterns. A little noise in the distance brings the patterns down the slopes.

## Fire and water: run the sequence on the graphics card

The targets are the droplets of the fourth post. There, Python computed every droplet for every frame and `matplotlib` drew it.

In the game a droplet is only two things: a point `c` and a number of steps. The vertex shader runs the sequence itself. Shortened, it looks like this:

```glsl
vec3 c = center + spread * position;
vec3 place = vec3(0.0);
for (int i = 0; i < 28; i++) {
  if (float(i) >= steps) break;
  vec3 p = place;
  place = c + vec3(
    p.x * p.x - p.y * p.y - p.z * p.z,
    2.0 * p.x * p.y - 0.3 * p.z * p.z,
    2.0 * p.x * p.z + 0.3 * p.y * p.z
  );
}
```

It is the same three lines as in Python. The eight targets have about 20,000 droplets together. To make the fire ring grow and shrink, the game changes one number per frame: `spread`, the radius of the ring.

Both shapes needed changes:

- **The ring stays away from the rim.** In the GIF it grows until it breaks apart. In the game the radius swings between 0.50 and 0.70, because a target has to keep its size.
- **The ring is red and yellow.** The GIF is blue and green, like the splash. In the game the player has to tell fire from water from far away.
- **The splash does not loop.** The GIF starts empty and fades out. A target cannot be invisible for a part of the time. The splash grows once before the run starts, and then its droplets only glide a little.
- **The splash turns in three directions.** The fourth post showed that the body is a narrow wedge from above. The points now take turns in three directions, 60 degrees apart, so it is round from every side.

## The ripple: 4 seconds become 0.9

A destroyed target disappears in the paddle ring of the third post. Fire goes out in water.

- **It is fast.** The GIF takes about 4 seconds. In that time a fast drone is 56 meters further on. The ripple takes 0.9 seconds.
- **It stops early.** The GIF runs `c1` from 0.46 to 0.24, and the rings close to a solid white disc. That disc would cover the next gate. The game stops at 0.34, while the middle is still open.
- **It is computed once.** 32 pictures of 256 × 256 values take 2 MB and about 0.2 seconds at load.

## What it costs

I measured a clean run of 103 seconds, replayed from its key log, on a laptop with integrated Radeon graphics at 2560 × 1440:

| View | Average frame | Slowest frame | Graphics card busy |
|---|---|---|---|
| Plain colors | 16.7 ms | 17.8 ms | 2.4 ms |
| Fractal | 16.7 ms | 17.9 ms | 2.7 ms |

The frame rate is 60 in both. The whole fractal look costs about 0.3 ms per frame.

One thing was slow, and it was not the fractal. The first shot in a new browser froze the picture for up to 67 ms. The cause was a dashed CSS border on the fire key, which the browser had to draw for the first time. A solid border fixed it.

## What this does not do

- **The main question is open.** Flying by typing is an idea, not a proven one. The play test that compares the fractal view with the plain one is not flown yet.
- **It is a prototype.** There is one course and no sound.
- **The pattern repeats.** It is mirrored at its edges, so the hills use one patch of the fractal again and again.
- **The measurement is from one laptop.** On slow computers the game goes to a lower quality by itself.
- **The fractal does not shape the hills.** It only colors them.

## What comes next

- The play test, with numbers: course time, missed gates and key presses between two gates.
- A better finger layout, if the key logs show that one finger does too much.

## Try it

1. Open [Liepa Drone](https://kargut.itch.io/liepa-drone) and click the game once, so it receives the keyboard.
2. Press L to fly forward and S to stop.
3. Press Enter to start a run over the course.
4. Press 3 to switch between the fractal view and the plain view.

The Python scripts behind the shapes are in the repository: [kargut/liepa-3d-mandelbrot](https://github.com/kargut/liepa-3d-mandelbrot).

| In the game | Script |
|---|---|
| Fire ring | `mandel3d_droplets_rings.py`, variant 5 |
| Water splash | `mandel3d_droplets_splash.py`, variant 5 |
| Ripple | `mandel3d_ripple_gif.py` |
| Pattern on the hills | `mandel3d_surface_follow.py`, `mandel3d_surface_cost.py` |

What is your course time? Which key was the hardest to find? And does the fractal view help you fly, or does it get in the way?

---

*AI disclosure: I built this game with Claude, an AI assistant. It wrote the code from step-by-step prompts, ran the measurements, made the pictures in this post and helped draft this text. The idea, the direction and the choices are mine.*
