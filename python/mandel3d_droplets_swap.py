"""3D Mandelbrot experiment: a splash animation where the cloud changes and c stays.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

A cloud of points sits around one point c near the rim of the set. Each point
of the cloud gives STEPS droplets: the first STEPS points of its sequence.
In the earlier animations c moved and the cloud kept its points. Here c stays
and the cloud changes from frame to frame:
  - SWAP:  this share of the points gets a new random place in every frame
  - SWING: the number of points goes up and down by this many
  - FADE:  a point with a new place fades in over this many frames, and
           fades out before it is replaced (0 = it appears at once)
  - DRIFT: every point moves around a small circle of this radius
           (for comparison: here the droplets move, they are not replaced)

BASE holds the common settings. Each entry of VARIANTS changes a few of them
and gives one animation, mandel3d_droplets_swap_01.gif and so on.
Every animation ends where it starts, so it loops without a jump.
For each animation the script prints what changes between two frames.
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
    C1=-0.125,         # the cross-section of the set that c is in
    ANGLE=0.6,         # direction from the center of the disc to the rim, in radians
    DEPTH=0.99,        # where c is: 0 = center of the disc, 1 = the rim
    SPRAY=0.12,        # radius of the cloud around c
    POINTS=150,        # points in the cloud
    SWAP=0.05,         # share of the points that gets a new place in each frame
    SWING=0,           # the number of points goes up and down by this many
    FADE=0,            # frames a point takes to fade in and to fade out
    DRIFT=0.0,         # radius of the small circle every point moves around
    DROP=30,           # size of the biggest droplet
    FRAMES=72,
)
VARIANTS = [
    ("5% of the points get a new place per frame", dict()),
    ("5% new per frame, 150 +- 30 points", dict(SWING=30)),
    ("20% new per frame, 150 +- 30 points", dict(SWAP=0.20, SWING=30)),
    ("5% new per frame, with fading, 150 +- 30 points", dict(SWING=30, FADE=6)),
    ("no new places: every point drifts a little", dict(SWAP=0.0, DRIFT=0.015)),
    ("drift, and 2% new per frame with fading", dict(SWAP=0.02, FADE=6, DRIFT=0.015)),
]

FRAME_MS = 80       # time per frame, in milliseconds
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


def in_ball(rng, count, radius):
    """Random points inside a ball."""
    points = rng.normal(size=(count, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return points * radius * rng.random((count, 1)) ** (1 / 3)


def animate(number, title, changes):
    s = dict(BASE, **changes)
    steps, frames_count = s["STEPS"], s["FRAMES"]
    center = np.array([s["C1"], 0.0, 0.0])
    direction = np.array([0.0, np.cos(s["ANGLE"]), np.sin(s["ANGLE"])])
    c = center + s["DEPTH"] * find_rim(center, direction, s["T"]) * direction
    rng = np.random.default_rng(1)
    slots = s["POINTS"] + s["SWING"]          # the most points the cloud ever has

    # Plan the whole animation first, so that it can end where it starts.
    # swapped[f, i] is True when point i gets a new place in frame f.
    swapped = rng.random((frames_count, slots)) < s["SWAP"]
    place = np.empty((frames_count, slots, 3))
    current = in_ball(rng, slots, s["SPRAY"])
    for f in range(2 * frames_count):         # two rounds: the second round starts from the end of the first
        change = swapped[f % frames_count]
        if f < frames_count:
            current[change] = in_ball(rng, change.sum(), s["SPRAY"])
            place[f] = current
        else:
            current[change] = place[f % frames_count][change]
            place[f % frames_count] = current
    # the drift: every point goes once around its own small circle
    side_a, side_b = in_ball(rng, slots, 1.0), in_ball(rng, slots, 1.0)
    start = rng.uniform(0, 2 * np.pi, slots)

    # how visible each point is in each frame: 1 = fully, 0 = not at all
    frame = np.arange(frames_count)[:, None]
    count = s["POINTS"] + s["SWING"] * np.sin(2 * np.pi * frame / frames_count)
    shown = np.clip(count - np.arange(slots)[None, :], 0, 1)          # points beyond the count are hidden
    if s["FADE"] > 0 and swapped.any():
        since = np.zeros((frames_count, slots))       # frames since the point got its place
        until = np.zeros((frames_count, slots))       # frames until it is replaced
        last = np.full(slots, 10 ** 6)
        for f in range(2 * frames_count):
            last = np.where(swapped[f % frames_count], 0, last + 1)
            since[f % frames_count] = last
        nxt = np.full(slots, 10 ** 6)
        for f in range(2 * frames_count - 1, -1, -1):
            until[f % frames_count] = nxt
            nxt = np.where(swapped[f % frames_count], 1, nxt + 1)
        shown = shown * np.clip(np.minimum(since + 1, until) / s["FADE"], 0, 1)

    step = np.repeat(np.arange(steps), slots)
    sizes = s["DROP"] * (1.0 - 0.75 * step / steps)
    base_color = water(step / (steps - 1))
    across, up = 2, 0                 # seen from the side

    def frame_points(f):
        turn = 2 * np.pi * f / frames_count + start
        moved = place[f] + s["DRIFT"] * (np.cos(turn)[:, None] * side_a + np.sin(turn)[:, None] * side_b)
        return droplets(c + moved, steps, s["T"]).reshape(-1, 3)

    first = frame_points(0)
    low_x, high_x = np.nanpercentile(first[:, across], [3, 97])
    low_y, high_y = np.nanpercentile(first[:, up], [3, 97])
    middle_x, middle_y = (low_x + high_x) / 2, (low_y + high_y) / 2

    fig = plt.figure(figsize=(PIXELS / 100, PIXELS / 100), dpi=100, facecolor=BACKGROUND)
    plot = fig.add_axes([0, 0, 1, 1])
    frames, moves, fresh, in_picture = [], [], [], []
    previous = None
    for f in range(frames_count):
        points = frame_points(f)
        x, y = points[:, across] - middle_x, points[:, up] - middle_y
        visible = np.tile(shown[f], steps)
        seen = (np.abs(x) < VIEW) & (np.abs(y) < VIEW) & (visible > 0)
        new = np.tile(swapped[f], steps) & seen
        if previous is not None:
            both = seen & previous[1] & ~np.tile(swapped[f], steps)
            moves.append(np.where(both, np.linalg.norm(points - previous[0], axis=1), np.nan))
            fresh.append(new.sum())
            in_picture.append(seen.sum())
        previous = (points, seen)

        colors = base_color.copy()
        colors[:, 3] = 0.6 * visible
        plot.clear()
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.axis("off")
        plot.scatter(x, y, s=sizes, c=colors, linewidths=0)
        plot.text(-VIEW * 0.95, -VIEW * 0.95, f"swap {number:02d}  {title}", color="#b9f0e2", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [f.quantize(colors=COLORS, dither=Image.Dither.NONE) for f in frames]
    name = OUTPUT / f"mandel3d_droplets_swap_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)

    moves = np.array(moves) / (2 * VIEW) * 100
    moves = moves[~np.isnan(moves)]
    print(f"swap {number:02d}  {title:<50}"
          f" droplets in the picture {int(np.mean(in_picture)):>5},"
          f" replaced per frame {100 * np.sum(fresh) / np.sum(in_picture):4.1f}%,"
          f" the others move {np.median(moves):.2f}% of the width, jumps {100 * (moves > JUMP).mean():4.1f}%,"
          f"  {name.stat().st_size / 1e6:.1f} MB")


OUTPUT.mkdir(exist_ok=True)
for number, (title, changes) in enumerate(VARIANTS, start=1):
    animate(number, title, changes)
print("Saved in", OUTPUT)
