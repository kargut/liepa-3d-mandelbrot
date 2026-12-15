"""3D Mandelbrot experiment: the droplet animation with ten different settings.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

A cloud of points sits around one point c. Each point of the cloud gives
STEPS droplets: the first STEPS points of its sequence. The animation moves c
and keeps the cloud, so every droplet can be followed from frame to frame.

BASE holds the settings of mandel3d_droplets_gif.py. Each entry of VARIANTS
changes a few of them and gives one animation, mandel3d_droplets_01.gif to
mandel3d_droplets_10.gif. To try your own, edit an entry or add one.
For each animation the script prints how smooth it is.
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
    C1=-0.125,         # which cross-section of the set c moves in
    ANGLE=0.6,         # direction from the center of the disc to the rim, in radians
    DEPTH_START=0.5,   # 0 = center of the disc, 1 = the rim
    DEPTH_END=1.004,
    PATH="line",       # "line": c slides from DEPTH_START to DEPTH_END and back
                       # "circle": c goes once around a circle of radius CIRCLE at DEPTH_START
    CIRCLE=0.06,
    CLOUD="ball",      # "ball": random points within SPRAY of c
                       # "ring": points on a ring of radius SPRAY around c
    SPRAY=0.12,        # size of the cloud
    SPRAY_POINTS=150,
    DROP=30,           # size of the biggest droplet
    VIEW_SIDE=True,    # True: seen from the side, False: seen from above
    FRAMES=90,
)
VARIANTS = [
    ("the settings of mandel3d_droplets_gif.py", dict()),
    ("only 10 steps: fewer and calmer droplets", dict(STEPS=10)),
    ("small cloud", dict(SPRAY=0.05)),
    ("large cloud", dict(SPRAY=0.25)),
    ("stops before the rim", dict(DEPTH_END=0.9)),
    ("the second, smaller disc", dict(C1=-1.0)),
    ("c goes around a small circle near the rim", dict(PATH="circle", DEPTH_START=0.93)),
    ("the cloud is a ring", dict(CLOUD="ring")),
    ("fine mist: 600 points, small droplets", dict(SPRAY_POINTS=600, DROP=9)),
    ("another direction", dict(ANGLE=2.0)),
]

FRAME_MS = 60       # time per frame, in milliseconds
VIEW = 1.3          # the picture is 2 * VIEW wide
PIXELS = 360        # pixels per side of the animation
COLORS = 64         # colors per animation; fewer gives smaller files
INSIDE_ITER = 300   # iterations before a point counts as "inside"
JUMP = 2.0          # a droplet that moves more than this % of the picture width in one frame "jumps"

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


def animate(number, title, changes):
    s = dict(BASE, **changes)
    steps, count = s["STEPS"], s["SPRAY_POINTS"]
    center = np.array([s["C1"], 0.0, 0.0])
    direction = np.array([0.0, np.cos(s["ANGLE"]), np.sin(s["ANGLE"])])
    rim = find_rim(center, direction, s["T"])

    # The cloud stays the same in every frame.
    rng = np.random.default_rng(1)
    if s["CLOUD"] == "ring":
        turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
        cloud = s["SPRAY"] * np.stack([0 * turn, np.cos(turn), np.sin(turn)], axis=1)
    else:
        cloud = rng.normal(size=(count, 3))
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        cloud *= s["SPRAY"] * rng.random((count, 1)) ** (1 / 3)

    # The path of c: one position per frame.
    start = center + s["DEPTH_START"] * rim * direction
    if s["PATH"] == "circle":
        turn = np.linspace(0, 2 * np.pi, s["FRAMES"], endpoint=False)
        side = np.array([0.0, -direction[2], direction[1]])
        path = start + s["CIRCLE"] * (np.outer(np.cos(turn), direction) + np.outer(np.sin(turn), side))
    else:
        depth = np.linspace(s["DEPTH_START"], s["DEPTH_END"], s["FRAMES"])
        path = center + np.outer(depth * rim, direction)

    # Droplet look: early steps are big and blue, late steps small and white.
    step = np.repeat(np.arange(steps), count)
    sizes = s["DROP"] * (1.0 - 0.75 * step / steps)
    across, up = (2, 0) if s["VIEW_SIDE"] else (1, 2)

    # Keep the droplets in the middle of the picture: center it between the first and the last frame.
    ends = droplets(path[[0, -1]].repeat(count, axis=0) + np.tile(cloud, (2, 1)), steps, s["T"]).reshape(-1, 3)
    low_x, high_x = np.nanpercentile(ends[:, across], [3, 97])
    low_y, high_y = np.nanpercentile(ends[:, up], [3, 97])
    middle_x, middle_y = (low_x + high_x) / 2, (low_y + high_y) / 2

    fig = plt.figure(figsize=(PIXELS / 100, PIXELS / 100), dpi=100, facecolor=BACKGROUND)
    plot = fig.add_axes([0, 0, 1, 1])
    frames, moves, previous = [], [], None
    for c in path:
        points = droplets(c + cloud, steps, s["T"]).reshape(-1, 3)
        x, y = points[:, across] - middle_x, points[:, up] - middle_y
        seen = (np.abs(x) < VIEW) & (np.abs(y) < VIEW)
        if previous is not None:      # movement of droplets that are in the picture in both frames
            moves.append(np.where(seen & previous[1], np.linalg.norm(points - previous[0], axis=1), np.nan))
        previous = (points, seen)
        plot.clear()
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.axis("off")
        plot.scatter(x, y, s=sizes, c=step, cmap=water, vmin=0, vmax=steps - 1, alpha=0.6, linewidths=0)
        plot.text(-VIEW * 0.95, -VIEW * 0.95, f"{number:02d}  {title}", color="#b9f0e2", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    if s["PATH"] != "circle":
        frames += frames[-2:0:-1]     # play backwards, so the loop has no jump
    frames = [f.quantize(colors=COLORS, dither=Image.Dither.NONE) for f in frames]
    name = OUTPUT / f"mandel3d_droplets_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)

    moves = np.array(moves) / (2 * VIEW) * 100
    moves = moves[~np.isnan(moves)]
    c_step = np.linalg.norm(path[1] - path[0])
    print(f"{number:02d}  {title:<44} rim {rim:.3f}  c per frame {c_step:.4f}"
          f"  median move {np.median(moves):.2f}%  jumps {100 * (moves > JUMP).mean():4.1f}%"
          f"  {name.stat().st_size / 1e6:.1f} MB")


OUTPUT.mkdir(exist_ok=True)
for number, (title, changes) in enumerate(VARIANTS, start=1):
    animate(number, title, changes)
print("Saved in", OUTPUT)
