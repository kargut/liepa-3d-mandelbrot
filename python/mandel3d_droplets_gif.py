"""3D Mandelbrot experiment: the droplet spray as an animation.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

A cloud of SPRAY_POINTS points sits around one point c. Each point of the
cloud gives STEPS droplets: the first STEPS points of its sequence.
The animation slides c from the middle of the set towards the rim and a
little past it (DEPTH_START to DEPTH_END), then back. The cloud keeps its
shape, so every droplet can be followed from frame to frame.
The script also prints how far the droplets move between two frames.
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

STEPS = 20          # droplets per point of the cloud
T = 0.3             # z^2 = -x - T*y, with yz = (T/2)*z
C1 = -0.125         # the cross-section where the disc is largest
ANGLE = 0.6         # direction from the center of the disc to the rim, in radians
RIM = 0.8801        # distance from the center to the rim along that direction
                    # (printed by mandel3d_droplets.py)
DEPTH_START, DEPTH_END = 0.5, 1.004   # 0 = center of the disc, 1 = the rim
SPRAY = 0.12        # radius of the cloud around c
SPRAY_POINTS = 150
FRAMES = 90         # frames from DEPTH_START to DEPTH_END
FRAME_MS = 60       # time per frame, in milliseconds
BACK = True         # play backwards after the last frame, so the loop has no jump
VIEW = 1.3          # the picture shows -VIEW to +VIEW
PIXELS = 420        # pixels per side of the animation

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#07407a"),   # blue
    (0.35, "#0f8a8c"),   # blue-green
    (0.60, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
BACKGROUND = "#02122b"   # deep water


def droplets(c):
    """First STEPS points of the sequence for every row of c. Shape: (STEPS, points, 3).

    A point that flies off becomes NaN from that step on, so it is not drawn.
    """
    c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2]
    a = np.zeros(len(c))
    b = np.zeros(len(c))
    z = np.zeros(len(c))
    out = np.empty((STEPS, len(c), 3))
    for i in range(STEPS):
        a, b, z = (a * a - b * b - z * z + c1,
                   2 * a * b - T * z * z + c2,
                   2 * a * z + T * b * z + c3)
        gone = ~(a * a + b * b + z * z < 100)
        a[gone] = b[gone] = z[gone] = np.nan
        out[i] = np.stack([a, b, z], axis=1)
    return out


water = LinearSegmentedColormap.from_list("water", PALETTE)
direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
center = np.array([C1, 0.0, 0.0])

# The cloud: random points inside a ball of radius SPRAY. It stays the same in every frame.
rng = np.random.default_rng(1)
cloud = rng.normal(size=(SPRAY_POINTS, 3))
cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
cloud *= SPRAY * rng.random((SPRAY_POINTS, 1)) ** (1 / 3)

# Droplet look: early steps are big and blue, late steps small and white.
step = np.repeat(np.arange(STEPS), SPRAY_POINTS)
sizes = 30 * (1.0 - 0.75 * step / STEPS)

fig = plt.figure(figsize=(PIXELS / 100, PIXELS / 100), dpi=100, facecolor=BACKGROUND)
plot = fig.add_axes([0, 0, 1, 1])
frames = []
moves = []
previous = None
for depth in np.linspace(DEPTH_START, DEPTH_END, FRAMES):
    points = droplets(center + depth * RIM * direction + cloud).reshape(-1, 3)
    if previous is not None:
        # only droplets that are inside the picture in both frames
        seen = (np.abs(points[:, [0, 2]]).max(axis=1) < VIEW) & (np.abs(previous[:, [0, 2]]).max(axis=1) < VIEW)
        moves.append(np.where(seen, np.linalg.norm(points - previous, axis=1), np.nan))
    previous = points

    plot.clear()
    plot.set_facecolor(BACKGROUND)
    plot.set_xlim(-VIEW, VIEW)
    plot.set_ylim(-VIEW, VIEW)
    plot.axis("off")
    plot.scatter(points[:, 2], points[:, 0], s=sizes, c=step, cmap=water,
                 vmin=0, vmax=STEPS - 1, alpha=0.6, linewidths=0)
    plot.text(-VIEW * 0.95, -VIEW * 0.95, f"depth {depth:.3f}", color="#b9f0e2", fontsize=9)
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))

# How smooth is it? Movement of a droplet between two frames, as a share of the picture width.
# A droplet that moves more than JUMP percent in one frame looks like a jump, not like motion.
JUMP = 2.0
moves = np.array(moves) / (2 * VIEW) * 100
late = np.tile(step >= STEPS // 2, (len(moves), 1))
c_step = (DEPTH_END - DEPTH_START) * RIM / (FRAMES - 1)
print(f"c moves {c_step:.4f} per frame")
print(f"Droplet movement per frame, in % of the picture width (a jump is more than {JUMP:g}):")
third = len(moves) // 3
for name, rows in (("first third", slice(0, third)),
                   ("middle third", slice(third, 2 * third)),
                   ("last third", slice(2 * third, None))):
    part, part_late = moves[rows], late[rows]
    ok = ~np.isnan(part)
    print(f"  {name:<13} half of the droplets move less than {np.median(part[ok]):.2f},"
          f"  jumps: {100 * (part[ok] > JUMP).mean():.1f}% of all,"
          f" {100 * (part[ok & ~part_late] > JUMP).mean():.1f}% of steps 1-{STEPS // 2},"
          f" {100 * (part[ok & part_late] > JUMP).mean():.1f}% of steps {STEPS // 2 + 1}-{STEPS}")

if BACK:
    frames += frames[-2:0:-1]
OUTPUT.mkdir(exist_ok=True)
frames[0].save(OUTPUT / "mandel3d_droplets.gif", save_all=True, append_images=frames[1:],
               duration=FRAME_MS, loop=0)
print("Saved", OUTPUT / "mandel3d_droplets.gif")
