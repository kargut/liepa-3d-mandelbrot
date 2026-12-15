"""3D Mandelbrot experiment: a splash animation with one body, not three.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

How many bodies a cloud of droplets has depends on where c is. In the widest
part of the set (c1 = -0.125, towards the rim) a sequence ends up going round
three places, so the droplets gather in three bodies. In the main body of the
set a sequence settles on one place, so there is one body. Here c is in the
main body, close to its rim, where the cloud still throws loose drops.

Like mandel3d_droplets_grow.py, the animation starts with START droplets and
adds the others until all are there:
  - ORDER "random":   point after point in random order, each with all its droplets
  - ORDER "outward":  point after point, the points nearest to c first
  - ORDER "steps":    step after step: first step 1 of every point, then step 2, ...
  - PACE "even":      the same number of new droplets in every frame
  - PACE "fast first" / "slow first": most of the droplets come early / late
After the last droplet the picture holds for a moment and fades out.

Each entry of VARIANTS gives one animation, mandel3d_droplets_one_01.gif and so on.
For each animation the script prints the number of droplets and how wide they spread.
Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # draw frames off screen
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

BASE = dict(
    STEPS=20,          # droplets per point of the cloud
    T=0.3,             # z^2 = -x - T*y, with yz = (T/2)*z
    C1=0.0,            # the cross-section of the set that c is in; the main body runs from about -0.45 to 0.2
    ANGLE=0.6,         # direction from the axis to the rim, in radians
    DEPTH=0.99,        # where c is: 0 = on the axis, 1 = the rim
    SPRAY=0.12,        # radius of the cloud around c
    POINTS=150,        # points in the cloud
    START=100,         # droplets in the first frame
    SKIP=0,            # leave out the first SKIP steps of every point
    ORDER="steps",
    PACE="fast first",
    DROP=30,           # size of the biggest droplet
)
VARIANTS = [
    ("step after step, fast first", dict()),
    ("step after step, without the first 4 steps", dict(SKIP=4)),
    ("points in random order", dict(ORDER="random", PACE="even")),
    ("fast first, c1 = -0.3", dict(C1=-0.3)),
    ("fast first, c1 = 0.2", dict(C1=0.2)),
    ("fast first, deeper inside, depth 0.9", dict(DEPTH=0.9)),
]

GROW_FRAMES = 60    # frames from START droplets to all droplets
HOLD_FRAMES = 12    # frames the full picture stays
FADE_FRAMES = 10    # frames the picture takes to fade out
SOFT = 3            # a new droplet takes about this many frames to appear fully
FRAME_MS = 70       # time per frame, in milliseconds
VIEW = 0.75         # the picture is 2 * VIEW wide
PIXELS = 360        # pixels per side of the animation
COLORS = 64         # colors per animation; fewer gives smaller files
INSIDE_ITER = 300   # iterations before a point counts as "inside"

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#07407a"),   # blue
    (0.35, "#0f8a8c"),   # blue-green
    (0.60, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
BACKGROUND = "#02122b"   # deep water
water = LinearSegmentedColormap.from_list("water", PALETTE)


def droplets(c, steps, t):
    """First `steps` points of the sequence for every row of c. Shape: (steps, points, 3).

    A point that flies off becomes NaN from that step on, so it is not drawn.
    """
    c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2]
    a = np.zeros(len(c))
    b = np.zeros(len(c))
    z = np.zeros(len(c))
    out = np.empty((steps, len(c), 3))
    for i in range(steps):
        a, b, z = (a * a - b * b - z * z + c1,
                   2 * a * b - t * z * z + c2,
                   2 * a * z + t * b * z + c3)
        gone = ~(a * a + b * b + z * z < 100)
        a[gone] = b[gone] = z[gone] = np.nan
        out[i] = np.stack([a, b, z], axis=1)
    return out


def find_rim(center, direction, t):
    """Distance from center to the last point along direction that is still inside the set."""
    def is_inside(c):
        a = b = z = 0.0
        for _ in range(INSIDE_ITER):
            a, b, z = (a * a - b * b - z * z + c[0],
                       2 * a * b - t * z * z + c[1],
                       2 * a * z + t * b * z + c[2])
            if a * a + b * b + z * z > 900:
                return False
        return True
    low, high = 0.0, 2.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if is_inside(center + middle * direction) else (low, middle)
    return low


def in_ball(rng, count, radius):
    """Random points inside a ball."""
    points = rng.normal(size=(count, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return points * radius * rng.random((count, 1)) ** (1 / 3)


def animate(number, title, changes):
    s = dict(BASE, **changes)
    steps, count = s["STEPS"], s["POINTS"]
    center = np.array([s["C1"], 0.0, 0.0])
    direction = np.array([0.0, np.cos(s["ANGLE"]), np.sin(s["ANGLE"])])
    c = center + s["DEPTH"] * find_rim(center, direction, s["T"]) * direction
    rng = np.random.default_rng(1)
    cloud = in_ball(rng, count, s["SPRAY"])

    # All droplets of the finished picture. Row = step * count + point.
    points = droplets(c + cloud, steps, s["T"]).reshape(-1, 3)
    step = np.repeat(np.arange(steps), count)
    point = np.tile(np.arange(count), steps)
    across, up = 2, 0                 # seen from the side
    x = points[:, across] - np.nanmedian(points[:, across])     # the body sits in the middle of the picture
    y = points[:, up] - np.nanmedian(points[:, up])
    seen = (np.abs(x) < VIEW) & (np.abs(y) < VIEW)      # droplets inside the picture
    seen &= step >= s["SKIP"]
    total = int(seen.sum())

    # The order in which the droplets appear: turn[i] = how many droplets come before droplet i.
    if s["ORDER"] == "outward":
        point_turn = np.argsort(np.argsort(np.linalg.norm(cloud, axis=1)))     # nearest to c first
    else:
        point_turn = rng.permutation(count)
    if s["ORDER"] == "steps":
        key = step * count + point_turn[point]          # all of step 1, then all of step 2, ...
    else:
        key = point_turn[point] * steps + step          # all droplets of one point, then the next point
    key = np.where(seen, key, 10 ** 9)                  # droplets outside the picture do not count
    turn = np.argsort(np.argsort(key))

    # How many droplets each frame shows.
    u = np.linspace(0, 1, GROW_FRAMES)
    if s["PACE"] == "fast first":
        share = 1 - (1 - u) ** 2.5
    elif s["PACE"] == "slow first":
        share = (np.exp(3 * u) - 1) / (np.exp(3) - 1)
    else:
        share = u
    shown = s["START"] + (total - s["START"]) * share
    shown = np.concatenate([shown, np.full(HOLD_FRAMES + FADE_FRAMES, total)])
    fade = np.concatenate([np.ones(GROW_FRAMES + HOLD_FRAMES), np.linspace(1, 0, FADE_FRAMES + 1)[1:]])
    soft = max((total - s["START"]) / GROW_FRAMES * SOFT, 1)     # droplets that are appearing at one time

    sizes = s["DROP"] * (1.0 - 0.75 * step / steps)
    base_color = water(step / (steps - 1))
    fig = plt.figure(figsize=(PIXELS / 100, PIXELS / 100), dpi=100, facecolor=BACKGROUND)
    plot = fig.add_axes([0, 0, 1, 1])
    frames, spread = [], []
    for f in range(len(shown)):
        visible = np.clip((shown[f] - turn) / soft + 1, 0, 1) * seen          # 1 = fully there
        there = visible > 0.5
        # the distance from the middle of the picture that holds 90% of the droplets shown
        spread.append(np.percentile(np.hypot(x[there], y[there]), 90) / (2 * VIEW) * 100)
        colors = base_color.copy()
        colors[:, 3] = 0.6 * visible * fade[f]
        plot.clear()
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.axis("off")
        plot.scatter(x[seen], y[seen], s=sizes[seen], c=colors[seen], linewidths=0)
        plot.text(-VIEW * 0.95, -VIEW * 0.95, f"one {number:02d}  {title}", color="#b9f0e2", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [f.quantize(colors=COLORS, dither=Image.Dither.NONE) for f in frames]
    name = OUTPUT / f"mandel3d_droplets_one_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)

    quarter, half = GROW_FRAMES // 4, GROW_FRAMES // 2
    print(f"one {number:02d}   {title:<36} droplets {int(shown[0])} -> {int(shown[quarter])} -> {int(shown[half])} -> {total}"
          f"   spread {spread[0]:.0f}% -> {spread[quarter]:.0f}% -> {spread[half]:.0f}% -> {spread[GROW_FRAMES - 1]:.0f}% of the width"
          f"   {name.stat().st_size / 1e6:.1f} MB")


OUTPUT.mkdir(exist_ok=True)
print("Droplets and spread at the start, after a quarter, after half, and at the end of the growth:")
for number, (title, changes) in enumerate(VARIANTS, start=1):
    animate(number, title, changes)
print("Saved in", OUTPUT)
