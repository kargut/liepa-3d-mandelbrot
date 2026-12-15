"""3D Mandelbrot experiment: splash animations where every point has its own speed and its own number of steps.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

A cloud of POINTS points sits around one point c in the main body of the set,
close to its rim. Each point gives droplets: the points of its sequence, step
after step. The droplets stay once they are there, so the picture grows.
In mandel3d_droplets_one.py all points did step 1 together, then step 2, ...
Here the points are out of step with each other:
  - SPEEDS:  every point gets its own speed, by chance between these two numbers
             (1 = the usual speed)
  - COUNTS:  every point gets its own number of steps, by chance between these two
  - GLIDE:   True: a new droplet starts where the droplet before it is and
             glides to its own place. False: it appears in its place.
  - VIEW_FROM: "side", "above", or "turning": the view turns by TURN degrees
             during the animation
  - GROW_FRAMES and FRAME_MS set how fast it all happens
After the last droplet the picture holds for a moment and fades out.

Each entry of VARIANTS gives one animation, mandel3d_droplets_splash_01.gif and so on.
For each animation the script prints how many droplets there are and how many are moving.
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
    T=0.3,             # z^2 = -x - T*y, with yz = (T/2)*z
    C1=0.0,            # the cross-section of the set that c is in
    ANGLE=0.6,         # direction from the axis to the rim, in radians
    DEPTH=0.99,        # where c is: 0 = on the axis, 1 = the rim
    SPRAY=0.12,        # radius of the cloud around c
    POINTS=150,        # points in the cloud
    SKIP=4,            # leave out the first SKIP steps of every point
    SPEEDS=(1.0, 1.0), # slowest and fastest point
    COUNTS=(20, 20),   # fewest and most steps of a point
    GLIDE=False,
    VIEW_FROM="side",
    TURN=120.0,        # degrees, for VIEW_FROM "turning"
    PACE="even",       # "even", or "fast first": most droplets come early
    GROW_FRAMES=60,    # frames until the last droplet is there
    FRAME_MS=70,       # time per frame, in milliseconds
    DROP=30,           # size of the biggest droplet
)
VARIANTS = [
    ("own speed", dict(SPEEDS=(0.7, 1.3))),
    ("own speed and own number of steps", dict(SPEEDS=(0.7, 1.3), COUNTS=(12, 28))),
    ("the same, and droplets glide", dict(SPEEDS=(0.7, 1.3), COUNTS=(12, 28), GLIDE=True)),
    ("glide, seen from above", dict(SPEEDS=(0.7, 1.3), COUNTS=(12, 28), GLIDE=True, VIEW_FROM="above")),
    ("glide, the view turns", dict(SPEEDS=(0.7, 1.3), COUNTS=(12, 28), GLIDE=True, VIEW_FROM="turning")),
    ("glide, three times faster", dict(SPEEDS=(0.7, 1.3), COUNTS=(12, 28), GLIDE=True, GROW_FRAMES=40, FRAME_MS=35)),
]

HOLD_FRAMES = 12    # frames the full picture stays
FADE_FRAMES = 10    # frames the picture takes to fade out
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
    count, skip, grow = s["POINTS"], s["SKIP"], s["GROW_FRAMES"]
    center = np.array([s["C1"], 0.0, 0.0])
    direction = np.array([0.0, np.cos(s["ANGLE"]), np.sin(s["ANGLE"])])
    c = center + s["DEPTH"] * find_rim(center, direction, s["T"]) * direction
    rng = np.random.default_rng(1)
    cloud = in_ball(rng, count, s["SPRAY"])
    speed = rng.uniform(*s["SPEEDS"], count)                     # each point's own speed
    own_steps = rng.integers(s["COUNTS"][0], s["COUNTS"][1] + 1, count)   # each point's own number of steps
    most = int(own_steps.max())

    # All droplets: place[k, i] is step k + 1 of point i. Before step 1 a sequence is at (0, 0, 0).
    place = droplets(c + cloud, most, s["T"])
    before = np.concatenate([np.zeros((1, count, 3)), place[:-1]])       # where the droplet before it is
    step = np.arange(most)[:, None] * np.ones((1, count), dtype=int)
    exists = (step >= skip) & (step < own_steps[None, :]) & ~np.isnan(place[..., 0])
    middle = np.nanmedian(place[exists], axis=0)                          # the body sits in the middle

    # Time. progress[f] says how many steps a point of speed 1 has done by frame f.
    # It is set so that the slowest point with the most steps is done at the last growing frame.
    u = np.linspace(0, 1, grow)
    pace = 1 - (1 - u) ** 2.5 if s["PACE"] == "fast first" else u
    progress = pace * (most - skip) / s["SPEEDS"][0]
    frames_count = grow + HOLD_FRAMES + FADE_FRAMES
    progress = np.concatenate([progress, np.full(HOLD_FRAMES + FADE_FRAMES, progress[-1])])
    fade = np.concatenate([np.ones(grow + HOLD_FRAMES), np.linspace(1, 0, FADE_FRAMES + 1)[1:]])

    sizes = s["DROP"] * (1.0 - 0.75 * step / most)
    base_color = water(step / (most - 1))
    fig = plt.figure(figsize=(PIXELS / 100, PIXELS / 100), dpi=100, facecolor=BACKGROUND)
    plot = fig.add_axes([0, 0, 1, 1])
    frames, there_count, moving_count, glide_length = [], [], [], []
    for f in range(frames_count):
        # how far each droplet is into its own appearing: below 0 not yet, 0..1 arriving, 1 there
        arrived = np.clip(progress[f] * speed[None, :] - (step - skip), 0, 1) * exists
        if s["GLIDE"]:
            ease = arrived * arrived * (3 - 2 * arrived)                  # slow start, slow stop
            now = before + (place - before) * ease[..., None]
            visible = np.clip(arrived * 4, 0, 1)
        else:
            now = place
            visible = arrived
        now = np.nan_to_num(now - middle)

        if s["VIEW_FROM"] == "above":
            x, y = now[..., 1], now[..., 2]
        elif s["VIEW_FROM"] == "turning":
            angle = np.radians(s["TURN"]) * f / (frames_count - 1)
            x, y = now[..., 2] * np.cos(angle) + now[..., 1] * np.sin(angle), now[..., 0]
        else:
            x, y = now[..., 2], now[..., 0]

        on = (visible > 0) & (np.abs(x) < VIEW) & (np.abs(y) < VIEW)
        moving = on & (arrived < 1)
        there_count.append(on.sum())
        moving_count.append(moving.sum())
        colors = base_color.copy()
        colors[..., 3] = 0.6 * visible * fade[f]
        plot.clear()
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.axis("off")
        plot.scatter(x[on], y[on], s=sizes[on], c=colors[on], linewidths=0)
        plot.text(-VIEW * 0.95, -VIEW * 0.95, f"splash {number:02d}  {title}", color="#b9f0e2", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [f.quantize(colors=COLORS, dither=Image.Dither.NONE) for f in frames]
    name = OUTPUT / f"mandel3d_droplets_splash_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=s["FRAME_MS"], loop=0)

    way = np.linalg.norm(np.nan_to_num(place - before), axis=2)[exists] / (2 * VIEW) * 100
    quarter, half = grow // 4, grow // 2
    print(f"splash {number:02d}  {title:<36} growth takes {grow * s['FRAME_MS'] / 1000:.1f} s,"
          f" droplets {there_count[quarter]} -> {there_count[half]} -> {there_count[grow - 1]},"
          f" arriving at one time {moving_count[quarter]} -> {moving_count[half]},"
          f" a droplet's way: {np.median(way):.0f}% of the width,"
          f"  {name.stat().st_size / 1e6:.1f} MB")


OUTPUT.mkdir(exist_ok=True)
print("Droplets after a quarter, after half and at the end of the growth; droplets arriving after a quarter and after half:")
for number, (title, changes) in enumerate(VARIANTS, start=1):
    animate(number, title, changes)
print("Saved in", OUTPUT)
