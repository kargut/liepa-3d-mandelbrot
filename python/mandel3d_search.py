"""3D Mandelbrot experiment: one hundred trials looking for a strike, a blast,
a burst, smoke, or a flame.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c

The truck cloud, the six Julia sets, the missile bow, the thunder drawings,
the settled dot, the seated burst and the smoke puffs are already measured.
These trials use other radii, other depths, other angles, other values of c1,
or another way of keeping the points alive.

  001-020  Strike. A ring, an arc, a line or eight spokes, stopped on its
           thinnest long step and laid along the shot the way the bow was.
           The known bow is the ring of radius 0.45 at depth 0.99, angle 0.6,
           c1 = 0, step 7. None of these twenty is that ring.

  021-040  Blast. A tight ball, a shell, a disc, a cross, a spiral or a pair,
           on the truck. Four start at the origin. The rest start at c, so
           the explosion is the one around the constant, not the jump from
           the origin onto c.

  041-060  Burst. A ball, a ring, a slab or a cross on the bridge, at a c1
           or a depth the six Julia sets did not use. The start is fitted
           to the scar. Later steps keep that fit, so a jump stays a jump.

  061-080  Smoke. A sheet, a disc, a needle or a ring in a long-life set,
           with points put back each frame. The birth is not the 0.70 by
           0.16 sheet at angle 0.6, and the depth is not 0.60 or 0.80.

  081-100  Flame. A period-3 cycle seated as a tongue on the truck, the
           same cycle with its previous stations left visible, a column of
           depths from inside the set to outside it, a fuse of those depths
           along the span, a near-rim ball, and coals under a tongue.

A strike is a step with at least 90% of its points still finite, the short
side under a fifth of the long side, laid at least 18 m along the shot and
at most 5.5 m across, whose nearest point comes within 0.5 m of the truck.
A blast is a fat cloud on the truck whose spread grows by 2.5 from its
smallest earlier spread, reaches 8 m, and is still within 12 m of the truck,
at step 8 or earlier. A burst is a bridge cloud that has lost half its
points and still covers 12 m to 70 m of the span. Smoke is a column or a
low sheet at the last frame, spread at least 0.5 m, the same tests as the
smoke pictures. A flame stands up in one frame: a column rooted on the
truck and taller than it is wide, or a trail with that same shape. A spark
that only jumps from station to station does not.

Pictures: python/output/mandel3d_search_001.gif and so on, through _100.
The contact sheet of the measured frame is mandel3d_search_sheet.png.
Needs:  pip install numpy pillow
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parent / "output"

T = 0.3
FAR = 8.0
INSIDE_ITER = 300
FLAT = 0.08
POINTS = 160
SEED = 11

TRUCK = (6.0, 2.0, 2.5)          # length, width, height
BRIDGE = (30.0, 4.0, 3.0)
DECK_Y = 4.0
DECK_THICK = 0.45
TRUCK_AT = np.array([0.0, TRUCK[2] / 2, 0.0])
BRIDGE_AT = np.array([0.0, DECK_Y + 0.45 / 2, 0.0])
SHOT_TRUCK = np.array([40.0, TRUCK[2] / 2, 0.0])
DRONE_AT = np.array([0.0, 2.5, 0.0])

ARC_FIT = 36.0
ARC_START = 1.0
GROUND_CLEAR = 0.5
TONGUE_H = 3.6
FUSE_LEN = 24.0

FOV = 60.0
ELEVATION = 14.0
WIDTH, HEIGHT = 640, 360
MARK = {"strike": 1.0, "play": 0.7, "replace": 0.55, "flame": 0.62}

SKY = np.array([0x3e, 0x4e, 0x64], dtype=np.uint8)
GROUND = (0x8b, 0x99, 0x84)
ROAD = (0x2a, 0x32, 0x28)
TRUCK_EDGE = (0xd9, 0xc7, 0xa4)
DECK_EDGE = (0xb7, 0xc4, 0xc8)
DRONE_EDGE = (0xf4, 0xef, 0xe6)
TEXT = (0xf4, 0xef, 0xe6)
HEAT = np.array([
    [0xff, 0xf6, 0xea],
    [0xf0, 0xd2, 0xa4],
    [0xd4, 0x92, 0x4a],
    [0x8a, 0x6a, 0x48],
    [0x4a, 0x40, 0x38],
], dtype=np.float64)

_RIM = {}


def spec(kind, title, **kw):
    row = dict(
        kind=kind, title=title, c1=0.0, angle=0.6, depth=0.99,
        start="ball", radius=0.40, at="origin", stage="truck",
        how="random", replace=12, span=160.0, turns=2.5, gap=0.15,
        long=0.50, short=0.22,
    )
    row.update(kw)
    return row


def build_trials():
    rows = []

    def add(kind, title, **kw):
        rows.append(spec(kind, title, **kw))

    # Strikes. Other rings, other depths, other angles, a line, an arc, spokes.
    for radius, title in (
        (0.20, "small ring, radius 0.20"),
        (0.30, "small ring, radius 0.30"),
        (0.35, "small ring, radius 0.35"),
        (0.55, "wide ring, radius 0.55"),
        (0.60, "wide ring, radius 0.60"),
        (0.70, "wide ring, radius 0.70"),
    ):
        add("strike", title, start="ring", radius=radius)
    add("strike", "ring inside the rim, depth 0.90", start="ring", radius=0.45, depth=0.90)
    add("strike", "ring inside the rim, depth 0.95", start="ring", radius=0.45, depth=0.95)
    add("strike", "ring outside, depth 1.04", start="ring", radius=0.45, depth=1.04)
    add("strike", "ring outside, depth 1.10", start="ring", radius=0.40, depth=1.10)
    add("strike", "ring at angle 0.25", start="ring", radius=0.40, angle=0.25, depth=0.97)
    add("strike", "ring at angle 1.00", start="ring", radius=0.40, angle=1.00, depth=0.97)
    add("strike", "ring at angle 1.60", start="ring", radius=0.40, angle=1.60, depth=0.97)
    add("strike", "ring at angle 2.20", start="ring", radius=0.40, angle=2.20, depth=0.97)
    add("strike", "ring on c1 -0.08", start="ring", radius=0.40, c1=-0.08, depth=0.99)
    add("strike", "ring on c1 -0.16", start="ring", radius=0.35, c1=-0.16, depth=0.95)
    add("strike", "a short line at c1 0", start="line", radius=0.55)
    add("strike", "a long line at c1 0", start="line", radius=1.10)
    add("strike", "an open arc, 160 degrees", start="arc", radius=0.50, span=160.0)
    add("strike", "eight spokes", start="spokes", radius=0.50)

    # Blasts. The first four start at the origin. The rest start on c.
    for depth, title in (
        (1.25, "tight ball at 0, depth 1.25"),
        (1.55, "tight ball at 0, depth 1.55"),
        (1.80, "tight ball at 0, depth 1.80"),
        (2.10, "tight ball at 0, depth 2.10"),
    ):
        add("play", title, stage="truck", start="ball", radius=0.06, depth=depth, at="origin", family="blast")
    for depth, title in (
        (1.20, "tight ball at c, depth 1.20"),
        (1.40, "tight ball at c, depth 1.40"),
        (1.60, "tight ball at c, depth 1.60"),
        (1.85, "tight ball at c, depth 1.85"),
    ):
        add("play", title, stage="truck", start="ball", radius=0.06, depth=depth, at="c", family="blast")
    add("play", "shell 0.12 at c, depth 1.30", stage="truck", start="shell", radius=0.12, depth=1.30, at="c", family="blast")
    add("play", "shell 0.22 at c, depth 1.30", stage="truck", start="shell", radius=0.22, depth=1.30, at="c", family="blast")
    add("play", "shell 0.35 at c, depth 1.45", stage="truck", start="shell", radius=0.35, depth=1.45, at="c", family="blast")
    add("play", "shell 0.50 at c, depth 1.45", stage="truck", start="shell", radius=0.50, depth=1.45, at="c", family="blast")
    add("play", "three-body ball at c, depth 1.25", stage="truck", start="ball", radius=0.10, c1=-0.125, depth=1.25, at="c", family="blast")
    add("play", "three-body ball at c, depth 1.50", stage="truck", start="ball", radius=0.10, c1=-0.125, depth=1.50, at="c", family="blast")
    add("play", "three-body ball at c, depth 1.75", stage="truck", start="ball", radius=0.10, c1=-0.125, depth=1.75, at="c", family="blast")
    add("play", "disc at c, depth 1.25", stage="truck", start="disc", radius=0.18, depth=1.25, at="c", family="blast")
    add("play", "disc at c, depth 1.55", stage="truck", start="disc", radius=0.18, depth=1.55, at="c", family="blast")
    add("play", "a cross at c, depth 1.45", stage="truck", start="cross", radius=0.20, depth=1.45, at="c", family="blast")
    add("play", "a spiral at c, depth 1.40", stage="truck", start="spiral", radius=0.25, depth=1.40, at="c", turns=2.0, family="blast")
    add("play", "two balls at c, depth 1.50", stage="truck", start="pair", radius=0.05, depth=1.50, at="c", gap=0.15, family="blast")

    # Bursts. Other c1, other depths, other starts, on the bridge.
    for c1, title in (
        (-0.04, "ball, c1 -0.04"),
        (-0.07, "ball, c1 -0.07"),
        (-0.10, "ball, c1 -0.10"),
        (-0.16, "ball, c1 -0.16"),
        (-0.22, "ball, c1 -0.22"),
        (-0.35, "ball, c1 -0.35"),
    ):
        add("play", title, stage="bridge", start="ball", radius=0.42, c1=c1, depth=0.99, family="burst")
    add("play", "three-body ball, depth 0.80", stage="bridge", start="ball", radius=0.36, c1=-0.125, depth=0.80, family="burst")
    add("play", "three-body ball, depth 0.92", stage="bridge", start="ball", radius=0.36, c1=-0.125, depth=0.92, family="burst")
    add("play", "three-body ball, depth 1.15", stage="bridge", start="ball", radius=0.36, c1=-0.125, depth=1.15, family="burst")
    add("play", "three-body ring, depth 0.96", stage="bridge", start="ring", radius=0.38, c1=-0.125, depth=0.96, family="burst")
    add("play", "three-body slab, depth 0.96", stage="bridge", start="sheet", long=0.50, short=0.50, c1=-0.125, depth=0.96, family="burst")
    add("play", "three-body cross, depth 0.96", stage="bridge", start="cross", radius=0.42, c1=-0.125, depth=0.96, family="burst")
    add("play", "ball, c1 -0.18, angle 0.30", stage="bridge", start="ball", radius=0.40, c1=-0.18, angle=0.30, depth=0.96, family="burst")
    add("play", "ball, c1 -0.18, angle 1.20", stage="bridge", start="ball", radius=0.40, c1=-0.18, angle=1.20, depth=0.96, family="burst")
    add("play", "ball, c1 -0.18, angle 2.00", stage="bridge", start="ball", radius=0.40, c1=-0.18, angle=2.00, depth=0.96, family="burst")
    add("play", "left-side ball, depth 0.75", stage="bridge", start="ball", radius=0.32, c1=-0.45, depth=0.75, family="burst")
    add("play", "left-side ball, depth 1.15", stage="bridge", start="ball", radius=0.32, c1=-0.45, depth=1.15, family="burst")
    add("play", "right-side ball, c1 0.12", stage="bridge", start="ball", radius=0.40, c1=0.12, depth=0.99, family="burst")
    add("play", "far-left ball, c1 -0.60", stage="bridge", start="ball", radius=0.30, c1=-0.60, depth=0.90, family="burst")
    add("play", "three-body ball, angle 1.50", stage="bridge", start="ball", radius=0.42, c1=-0.125, angle=1.50, depth=0.99, family="burst")

    # Smoke. Other depths, other angles, other births, other ways to replace.
    for depth, title in (
        (0.20, "sheet, depth 0.20"),
        (0.35, "sheet, depth 0.35"),
        (0.50, "sheet, depth 0.50"),
        (0.72, "sheet, depth 0.72"),
        (0.88, "sheet, depth 0.88"),
        (0.94, "sheet, depth 0.94"),
    ):
        add("replace", title, stage="truck", start="sheet", depth=depth, angle=0.9, long=0.50, short=0.22, family="smoke")
    for angle, title in (
        (0.20, "sheet, angle 0.20"),
        (1.30, "sheet, angle 1.30"),
        (1.90, "sheet, angle 1.90"),
        (2.50, "sheet, angle 2.50"),
    ):
        add("replace", title, stage="truck", start="sheet", depth=0.50, angle=angle, long=0.48, short=0.20, family="smoke")
    add("replace", "a disc, depth 0.48", stage="truck", start="disc", radius=0.32, depth=0.48, angle=0.9, family="smoke")
    add("replace", "a needle, depth 0.48", stage="truck", start="sheet", long=0.90, short=0.05, depth=0.48, angle=0.9, family="smoke")
    add("replace", "a ring, depth 0.48", stage="truck", start="ring", radius=0.28, depth=0.48, angle=0.9, family="smoke")
    add("replace", "oldest points put back", stage="truck", start="sheet", depth=0.55, angle=1.1, long=0.46, short=0.20, how="oldest", replace=16, family="smoke")
    add("replace", "births on the rim of the sheet", stage="truck", start="sheet", depth=0.55, angle=1.1, long=0.46, short=0.20, how="edge", replace=12, family="smoke")
    add("replace", "sheet, c1 0.10", stage="truck", start="sheet", c1=0.10, angle=1.1, depth=0.62, long=0.42, short=0.18, family="smoke")
    add("replace", "sheet, c1 -0.05", stage="truck", start="sheet", c1=-0.05, angle=1.1, depth=0.62, long=0.42, short=0.18, family="smoke")
    add("replace", "sheet, c1 0.18", stage="truck", start="sheet", c1=0.18, angle=1.1, depth=0.62, long=0.42, short=0.18, family="smoke")
    add("replace", "bridge sheet, angle 1.40", stage="bridge", start="sheet", depth=0.42, angle=1.4, long=0.55, short=0.18, replace=16, family="smoke")
    add("replace", "bridge sheet, wide birth", stage="bridge", start="sheet", c1=-0.15, angle=0.8, depth=0.30, long=0.80, short=0.36, replace=20, family="smoke")

    # Flames. Period-3 tongues, trails, columns, fuses, a bounce, coals.
    tongues = (
        (-0.08, 0.60, 0.85, "period-3 tongue, c1 -0.08"),
        (-0.10, 0.80, 0.88, "period-3 tongue, c1 -0.10"),
        (-0.12, 0.40, 0.80, "period-3 tongue, c1 -0.12"),
        (-0.15, 1.20, 0.88, "period-3 tongue, c1 -0.15"),
        (-0.17, 0.80, 0.90, "period-3 tongue, c1 -0.17"),
        (-0.19, 0.40, 0.94, "period-3 tongue, c1 -0.19"),
    )
    for c1, angle, depth, title in tongues:
        add("tongue", title, stage="truck", start="ball", radius=0.28, c1=c1, angle=angle, depth=depth, family="flame")
    for c1, angle, depth, title in (
        (-0.08, 0.60, 0.85, "tongue with a trail, c1 -0.08"),
        (-0.12, 0.40, 0.80, "tongue with a trail, c1 -0.12"),
        (-0.15, 1.20, 0.88, "tongue with a trail, c1 -0.15"),
        (-0.19, 0.40, 0.94, "tongue with a trail, c1 -0.19"),
    ):
        add("trail", title, stage="truck", start="ball", radius=0.28, c1=c1, angle=angle, depth=depth, family="flame")
    add("column", "column, depths 0.35 to 1.05", stage="truck", depth=0.35, depth2=1.05, family="flame")
    add("column", "column, depths 0.55 to 1.25", stage="truck", depth=0.55, depth2=1.25, family="flame")
    add("column", "column, depths 0.80 to 1.45", stage="truck", depth=0.80, depth2=1.45, family="flame")
    add("column", "column, depths 0.40 to 1.60", stage="truck", depth=0.40, depth2=1.60, family="flame")
    add("fuse", "fuse along the span, 0.50 to 1.30", stage="bridge", depth=0.50, depth2=1.30, family="flame")
    add("fuse", "fuse along the span, 0.70 to 1.50", stage="bridge", depth=0.70, depth2=1.50, family="flame")
    add("play", "near-rim bounce, depth 1.06", stage="truck", start="ball", radius=0.20, depth=1.06, fills=(0.8, 1.2, 0.6), focus=(0.0, 1.4, 0.0), family="flame")
    add("play", "near-rim bounce, depth 1.18", stage="truck", start="ball", radius=0.20, depth=1.18, fills=(0.8, 1.2, 0.6), focus=(0.0, 1.4, 0.0), family="flame")
    add("stack", "coals under a period-3 tongue", stage="truck", family="flame")
    add("trail", "spiral on the period-3, with a trail", stage="truck", start="spiral", radius=0.35, turns=3.0, c1=-0.12, angle=0.80, depth=0.88, family="flame")
    return rows


TRIALS = build_trials()


def find_rim(center, direction):
    def is_inside(c):
        a = b = z = 0.0
        for _ in range(INSIDE_ITER):
            a, b, z = (a * a - b * b - z * z + c[0],
                       2 * a * b - T * z * z + c[1],
                       2 * a * z + T * b * z + c[2])
            if a * a + b * b + z * z > 900:
                return False
        return True

    low, high = 0.0, 2.0
    for _ in range(40):
        middle = (low + high) / 2
        if is_inside(center + middle * direction):
            low = middle
        else:
            high = middle
    return low


def ray(c1, angle):
    key = (round(float(c1), 5), round(float(angle), 5))
    if key not in _RIM:
        direction = np.array([0.0, np.cos(angle), np.sin(angle)])
        center = np.array([float(c1), 0.0, 0.0])
        _RIM[key] = (find_rim(center, direction), direction, center)
    return _RIM[key]


def place_c(trial):
    rim, direction, center = ray(trial["c1"], trial["angle"])
    depth = trial["depth"]
    if isinstance(depth, (tuple, list)):
        depth = depth[0]
    return center + float(depth) * rim * direction, direction, rim, center


def basis(direction):
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(helper, direction))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    across = np.cross(direction, helper)
    across /= np.linalg.norm(across)
    around = np.cross(direction, across)
    return across, around


def sample_start(trial, c, direction, count, rng, resample=False, edge=False):
    kind = trial["start"]
    radius = float(trial["radius"])
    center = c if trial["at"] == "c" else np.zeros(3)
    across, around = basis(direction)
    if kind == "ball":
        points = rng.normal(size=(count, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        return center + points * radius * rng.random((count, 1)) ** (1 / 3)
    if kind == "shell":
        points = rng.normal(size=(count, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        return center + points * radius
    if kind == "ring":
        if resample:
            angle = rng.random(count) * 2 * np.pi
        else:
            angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return center + radius * (np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * around)
    if kind == "arc":
        span = np.radians(float(trial["span"]))
        angle = np.linspace(-span / 2, span / 2, count)
        return center + radius * (np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * around)
    if kind == "line":
        along = np.linspace(-radius, radius, count)
        return center + along[:, None] * direction
    if kind == "sheet":
        angle = rng.random(count) * 2 * np.pi
        if edge:
            unit = np.sqrt(0.72 ** 2 + rng.random(count) * (1 - 0.72 ** 2))
        else:
            unit = np.sqrt(rng.random(count))
        return center + (unit * np.cos(angle) * trial["long"])[:, None] * direction \
            + (unit * np.sin(angle) * trial["short"])[:, None] * across
    if kind == "disc":
        angle = rng.random(count) * 2 * np.pi
        unit = np.sqrt(rng.random(count)) * radius
        return center + (unit * np.cos(angle))[:, None] * across + (unit * np.sin(angle))[:, None] * around
    if kind == "spokes":
        arms = 8
        per = count // arms
        points = []
        for arm in range(arms):
            angle = 2 * np.pi * arm / arms
            heading = np.cos(angle) * across + np.sin(angle) * around
            along = np.linspace(0.08 * radius, radius, per)
            points.append(center + along[:, None] * heading)
        return np.concatenate(points)
    if kind == "spiral":
        theta = np.linspace(0, float(trial["turns"]) * 2 * np.pi, count)
        unit = np.linspace(0.05 * radius, radius, count)
        return center + (unit * np.cos(theta))[:, None] * across + (unit * np.sin(theta))[:, None] * around
    if kind == "cross":
        per = count // 3
        points = []
        for axis in (direction, across, around):
            along = np.linspace(-radius, radius, per)
            points.append(center + along[:, None] * axis)
        return np.concatenate(points)
    if kind == "pair":
        half = count // 2
        shift = np.array([float(trial["gap"]), 0.0, 0.0])
        left = sample_start(dict(trial, start="ball"), c - shift, direction, half, rng, resample)
        right = sample_start(dict(trial, start="ball"), c + shift, direction, count - half, rng, resample)
        return np.concatenate([left, right])
    raise ValueError(kind)


def iterate(starts, c, steps):
    count = len(starts)
    place = np.empty((steps, count, 3))
    a, b, z = starts[:, 0].copy(), starts[:, 1].copy(), starts[:, 2].copy()
    if np.shape(c) == (3,):
        c1, c2, c3 = float(c[0]), float(c[1]), float(c[2])
    else:
        c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2]
    place[0] = np.stack([a, b, z], axis=1)
    for step in range(1, steps):
        a, b, z = (a * a - b * b - z * z + c1,
                   2 * a * b - T * z * z + c2,
                   2 * a * z + T * b * z + c3)
        bad = ~(np.isfinite(a) & (a * a + b * b + z * z < FAR * FAR))
        a = a.copy()
        b = b.copy()
        z = z.copy()
        a[bad] = b[bad] = z[bad] = np.nan
        place[step] = np.stack([a, b, z], axis=1)
    return place


def finite(points):
    if len(points) == 0:
        return points
    return points[np.isfinite(points[:, 0])]


def fit_cloud(starts, fills):
    body = np.median(starts, axis=0)
    sample = starts - body
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]].copy()
    if np.dot(np.cross(axes[:, 0], axes[:, 1]), axes[:, 2]) < 0:
        axes[:, 2] *= -1
    half = np.percentile(np.abs(sample @ axes), 90, axis=0)
    half = np.maximum(half, 1e-4)
    long_scale = fills[0] / half[0]
    scale = np.array([
        long_scale if half[k] < FLAT * half[0] else fills[k] / half[k]
        for k in range(3)
    ])
    return body, axes, scale


def lay(points, body, axes, scale, center, stage):
    local = (points - body) @ axes
    out = np.full_like(points, np.nan)
    good = np.isfinite(points[:, 0])
    loc = local[good]
    if stage == "bridge":
        out[good, 0] = center[0] + loc[:, 0] * scale[0]
        out[good, 1] = center[1] + loc[:, 2] * scale[2]
        out[good, 2] = center[2] + loc[:, 1] * scale[1]
    else:
        out[good, 0] = center[0] + loc[:, 0] * scale[0]
        out[good, 1] = center[1] + loc[:, 1] * scale[1]
        out[good, 2] = center[2] + loc[:, 2] * scale[2]
    return out


def frame_of(points):
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]].copy()
    along = sample @ axes[:, 0]
    far = np.argmax(np.linalg.norm(sample, axis=1))
    if along[far] < 0:
        axes[:, 0] *= -1
        along = -along
    side = sample @ axes[:, 1]
    middle = (along > np.percentile(along, 30)) & (along < np.percentile(along, 70))
    if np.any(middle) and np.mean(side[middle]) < 0:
        axes[:, 1] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return cen, axes


def strike_step(place):
    best = None
    fallback = None
    count = place.shape[1]
    # Step 0 is the start. A line drawn as a line is not a strike the orbit made.
    for step in range(1, place.shape[0]):
        points = finite(place[step])
        if len(points) < 8:
            continue
        cen, axes = frame_of(points)
        coords = (points - cen) @ axes
        spans = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
        length = float(spans[0])
        width = float(max(spans[1], 1e-9))
        ratio = width / length if length > 1e-6 else 99.0
        frac = len(points) / count
        if frac >= 0.90 and ratio < 0.20 and length > 0.05:
            if best is None or length > best[0]:
                best = (length, step, ratio)
        if frac >= 0.75 and (fallback is None or ratio < fallback[0]):
            fallback = (ratio, step)
    if best is not None:
        return best[1], True
    if fallback is not None:
        return fallback[1], False
    return 0, False


def layout_strike(points):
    alive = finite(points)
    world = np.full((len(points), 3), np.nan)
    if len(alive) < 5:
        return world
    cen, axes = frame_of(alive)
    local = (alive - cen) @ axes
    full = float(np.max(local[:, 0]) - np.min(local[:, 0]))
    if full < 1e-6:
        return world
    scale = ARC_FIT / full
    shift = ARC_START - float(np.min(local[:, 0])) * scale
    lift = GROUND_CLEAR - float(np.min(local[:, 1])) * scale
    good = np.isfinite(points[:, 0])
    world[good, 0] = local[:, 0] * scale + shift
    world[good, 1] = local[:, 1] * scale + lift
    world[good, 2] = local[:, 2] * scale
    return world


def dedup(world, shade):
    good = np.isfinite(world[:, 0])
    if good.sum() == 0:
        return world, shade
    key = np.round(world[good], 3)
    _, index = np.unique(key, axis=0, return_index=True)
    keep = np.zeros(len(world), dtype=bool)
    keep[np.flatnonzero(good)[np.sort(index)]] = True
    out = np.full_like(world, np.nan)
    out[keep] = world[keep]
    shade = shade.copy()
    shade[~keep] = np.nan
    return out, shade


def span(values):
    if len(values) < 2:
        return 0.0
    return float(np.percentile(values, 95) - np.percentile(values, 5))


def describe(world, stage):
    points = finite(world)
    if len(points) < 4:
        return None
    med = np.median(points, axis=0)
    spread = float(np.percentile(np.linalg.norm(points - med, axis=1), 90))
    length, height, width = span(points[:, 0]), span(points[:, 1]), span(points[:, 2])
    if stage == "shot":
        center = SHOT_TRUCK
        half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    elif stage == "bridge":
        center = BRIDGE_AT
        half = np.array([BRIDGE[0] / 2, BRIDGE[2] / 2, BRIDGE[1] / 2])
    else:
        center = TRUCK_AT
        half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    outside = np.maximum(np.abs(points - center) - half, 0.0)
    gap = float(np.linalg.norm(outside, axis=1).min())
    inside = bool(np.all(np.abs(med - center) <= half + 1e-6))
    if stage == "bridge":
        scar = int(np.sum(
            (np.abs(points[:, 0] - center[0]) <= BRIDGE[0] / 2)
            & (np.abs(points[:, 2] - center[2]) <= BRIDGE[1] / 2)
            & (points[:, 1] >= DECK_Y)
            & (points[:, 1] <= DECK_Y + BRIDGE[2])
        ))
        on = (abs(float(med[0] - center[0])) <= BRIDGE[0] / 2
              and abs(float(med[2] - center[2])) <= BRIDGE[1] / 2
              and float(med[1]) > DECK_Y)
    else:
        scar = 0
        on = abs(float(med[0] - center[0])) <= half[0] and abs(float(med[2] - center[2])) <= half[2]
    distance = float(np.linalg.norm(med - center))
    return dict(
        n=len(points), spread=spread, length=length, height=height, width=width,
        med=med, gap=gap, inside=inside, on=on, scar=scar, distance=distance,
    )


def column_ok(row):
    if row is None or row["spread"] < 0.5:
        return False
    tall = row["height"] > row["length"] and row["height"] > row["width"]
    roof = row["med"][1] >= TRUCK_AT[1] + TRUCK[2] / 2
    return tall and (row["inside"] or (row["on"] and roof))


def sheet_ok(row):
    if row is None:
        return False
    return (row["height"] < 1.0 and row["on"] and row["med"][1] > DECK_Y
            and row["length"] >= 1.0)


def box_gap_hit(row):
    return row is not None and row["gap"] <= 0.5 and row["length"] >= 18.0 and max(row["height"], row["width"]) <= 5.5


def heat_color(shade):
    shade = float(np.clip(shade, 0.0, 1.0))
    x = shade * (len(HEAT) - 1)
    i = min(int(x), len(HEAT) - 2)
    t = x - i
    return HEAT[i] * (1 - t) + HEAT[i + 1] * t


def camera_for(stage):
    if stage == "shot":
        look = np.array([20.0, 2.2, 0.0])
        distance = 40.0
    elif stage == "bridge":
        look = np.array([0.0, 3.2, 0.0])
        distance = 40.0
    else:
        look = TRUCK_AT.copy()
        distance = 15.0
    elev = np.radians(ELEVATION)
    eye = look + distance * np.array([0.0, np.sin(elev), np.cos(elev)])
    forward = look - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, right, up, forward


def project(points, eye, right, up, forward):
    rel = points - eye
    depth = rel @ forward
    x = (rel @ right) / depth * (1 / np.tan(np.radians(FOV) / 2) / (WIDTH / HEIGHT))
    y = (rel @ up) / depth * (1 / np.tan(np.radians(FOV) / 2))
    px = (x * 0.5 + 0.5) * WIDTH
    py = (0.5 - y * 0.5) * HEIGHT
    return px, py, depth


def clip_segment(p, q, eye, forward):
    near = 0.45
    zp = float((p - eye) @ forward)
    zq = float((q - eye) @ forward)
    if zp < near and zq < near:
        return None
    if zp < near or zq < near:
        if zp < near:
            share = (near - zp) / (zq - zp + 1e-12)
            p = p + share * (q - p)
        else:
            share = (near - zq) / (zp - zq + 1e-12)
            q = q + share * (p - q)
    return p, q


def draw_line(draw, p, q, eye, right, up, forward, color, width=1):
    ends = clip_segment(p, q, eye, forward)
    if ends is None:
        return
    px, py, depth = project(np.stack(ends), eye, right, up, forward)
    if np.any(depth <= 0.4):
        return
    if max(abs(px[0]), abs(px[1])) > WIDTH * 1.6 or max(abs(py[0]), abs(py[1])) > HEIGHT * 1.6:
        return
    draw.line([(float(px[0]), float(py[0])), (float(px[1]), float(py[1]))], fill=color, width=width)


def box_wire(draw, center, size, eye, right, up, forward, color):
    hx, hy, hz = size[0] / 2, size[2] / 2, size[1] / 2
    corners = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                corners.append(center + np.array([x, y, z]))

    def index(ix, iy, iz):
        return ix * 4 + iy * 2 + iz

    for ix, iy, iz, axis in (
        (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 0, 1, 1),
        (0, 0, 0, 2), (1, 0, 0, 2), (0, 1, 0, 2), (1, 1, 0, 2),
    ):
        bit = (4, 2, 1)[axis]
        draw_line(draw, corners[index(ix, iy, iz)], corners[index(ix, iy, iz) ^ bit],
                  eye, right, up, forward, color, 2)


def paint_disc(img, cx, cy, radius, rgb, alpha):
    radius = float(np.clip(radius, 0.6, 16.0))
    r = int(np.ceil(radius))
    x0 = int(cx) - r
    y0 = int(cy) - r
    x1 = x0 + 2 * r + 1
    y1 = y0 + 2 * r + 1
    if x1 <= 0 or y1 <= 0 or x0 >= WIDTH or y0 >= HEIGHT:
        return
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x1, WIDTH), min(y1, HEIGHT)
    yy, xx = np.ogrid[ya:yb, xa:xb]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    if not np.any(mask):
        return
    patch = img[ya:yb, xa:xb]
    mixed = patch[mask].astype(np.float64) * (1 - alpha) + rgb * alpha
    patch[mask] = mixed.astype(np.uint8)


def scene_lines(draw, stage, eye, right, up, forward):
    if stage == "shot":
        x0, x1 = -10, 70
    else:
        x0, x1 = -40, 40
    for x in range(x0, x1 + 1, 10):
        draw_line(draw, np.array([x, 0.0, -16.0]), np.array([x, 0.0, 16.0]),
                  eye, right, up, forward, GROUND, 1)
    for z in range(-16, 17, 8):
        draw_line(draw, np.array([x0, 0.0, z]), np.array([x1, 0.0, z]),
                  eye, right, up, forward, GROUND, 1)
    road = np.array([
        [x0, 0.02, -2.4], [x1, 0.02, -2.4], [x1, 0.02, 2.4], [x0, 0.02, 2.4],
    ])
    if np.all((road - eye) @ forward > 0.45):
        px, py, _ = project(road, eye, right, up, forward)
        draw.polygon([(float(px[i]), float(py[i])) for i in range(4)], fill=ROAD)
    if stage == "bridge":
        deck = np.array([0.0, DECK_Y - DECK_THICK / 2, 0.0])
        box_wire(draw, deck, (BRIDGE[0], BRIDGE[1], DECK_THICK), eye, right, up, forward, DECK_EDGE)
        for pier_x in (-12.0, 12.0):
            box_wire(draw, np.array([pier_x, DECK_Y / 2, 0.0]), (0.8, 1.0, DECK_Y),
                     eye, right, up, forward, DECK_EDGE)
    elif stage == "shot":
        box_wire(draw, SHOT_TRUCK, TRUCK, eye, right, up, forward, TRUCK_EDGE)
        box_wire(draw, DRONE_AT, (1.2, 1.2, 0.7), eye, right, up, forward, DRONE_EDGE)
    else:
        box_wire(draw, TRUCK_AT, TRUCK, eye, right, up, forward, TRUCK_EDGE)


def render_frame(world, shade, stage, eye, right, up, forward, caption, mark):
    img = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[:] = SKY
    pilot = Image.fromarray(img)
    draw = ImageDraw.Draw(pilot)
    scene_lines(draw, stage, eye, right, up, forward)
    img = np.asarray(pilot).copy()
    good = np.isfinite(world[:, 0]) & np.isfinite(shade)
    if np.any(good):
        pts = world[good]
        tones = shade[good]
        px, py, depth = project(pts, eye, right, up, forward)
        keep = (depth > 0.5) & (px > -20) & (px < WIDTH + 20) & (py > -20) & (py < HEIGHT + 20)
        if np.any(keep):
            order = np.argsort(depth[keep])[::-1]
            px, py, depth, tones = px[keep][order], py[keep][order], depth[keep][order], tones[keep][order]
            focal = (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            for i in range(len(px)):
                radius = (mark * (1.05 - 0.35 * tones[i])) / depth[i] * focal / 2
                paint_disc(img, px[i], py[i], radius, heat_color(tones[i]), 0.86)
    frame = Image.fromarray(img)
    pen = ImageDraw.Draw(frame)
    pen.multiline_text((12, HEIGHT - 46), caption, fill=TEXT, font=FONT, spacing=2)
    return frame


def font_of(size):
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


FONT = font_of(15)


def hold_frames(frame, count):
    """Pillow drops identical frames, so each copy carries a different sky pixel."""
    frames = []
    for i in range(count):
        copy = frame.copy()
        copy.putpixel((i, HEIGHT - 1), (0x3e, 0x4e, 0x64 if i % 2 == 0 else 0x3f))
        frames.append(copy)
    return frames


def save_gif(frames, durations, name):
    packed = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    path = OUTPUT / name
    packed[0].save(path, save_all=True, append_images=packed[1:], duration=durations, loop=0)
    return path


def thumb(frame):
    return frame.resize((192, 108), Image.Resampling.BILINEAR)


def ages_of(step, count):
    return np.full(count, step, dtype=float)


def shade_along(world):
    points = world[:, 0]
    good = np.isfinite(points)
    shade = np.full(len(world), np.nan)
    if good.sum() < 2:
        shade[good] = 0.2
        return shade
    lo, hi = np.percentile(points[good], [5, 95])
    if hi - lo < 1e-6:
        shade[good] = 0.15
    else:
        shade[good] = np.clip(1.0 - (points[good] - lo) / (hi - lo), 0, 1)
    return shade


def gradient_clouds(trial, steps):
    rim, direction, center = ray(trial["c1"], trial["angle"])
    depths = np.linspace(trial["depth"], trial["depth2"], POINTS)
    cs = center + depths[:, None] * rim * direction
    starts = np.zeros((POINTS, 3))
    place = iterate(starts, cs, steps)
    return place, depths, direction


def column_map(place, direction, foot, span_m, axis):
    birth = finite(place[1])
    if len(birth) < 4:
        birth = finite(place[0])
    along = birth @ direction
    lo, hi = np.percentile(along, [5, 95])
    scale = span_m / max(float(hi - lo), 1e-3)
    across, around = basis(direction)
    side_u = np.array([1.0, 0.0, 0.0]) if axis == "up" else np.array([0.0, 1.0, 0.0])
    side_v = np.array([0.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0]) if axis == "up" else np.array([1.0, 0.0, 0.0])

    def apply(points):
        out = np.full_like(points, np.nan)
        good = np.isfinite(points[:, 0])
        a = points[good] @ direction
        u = points[good] @ across
        v = points[good] @ around
        out[good] = foot + (a - lo)[:, None] * scale * up \
            + u[:, None] * scale * side_u + v[:, None] * scale * side_v
        return out

    return apply


def tongue_map(place, foot, height):
    pool = place[6:].reshape(-1, 3)
    pool = finite(pool)
    if len(pool) < 8:
        pool = finite(place.reshape(-1, 3))
    if len(pool) < 8:
        return None
    body = np.median(pool, axis=0)
    sample = pool - body
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]].copy()
    if np.dot(np.cross(axes[:, 0], axes[:, 1]), axes[:, 2]) < 0:
        axes[:, 2] *= -1
    local = sample @ axes
    span = float(np.percentile(local[:, 0], 95) - np.percentile(local[:, 0], 5))
    scale = height / max(span, 1e-3)
    lo = float(np.percentile(local[:, 0], 5))

    def apply(points):
        out = np.full_like(points, np.nan)
        good = np.isfinite(points[:, 0])
        loc = (points[good] - body) @ axes
        out[good, 0] = foot[0] + loc[:, 1] * scale
        out[good, 1] = foot[1] + (loc[:, 0] - lo) * scale
        out[good, 2] = foot[2] + loc[:, 2] * scale
        return out

    return apply


def play_worlds(place, trial):
    stage = trial["stage"]
    if stage == "bridge":
        fills = trial.get("fills", (BRIDGE[0] / 2, BRIDGE[1] / 2, BRIDGE[2] / 2))
        center = np.array(trial.get("focus", BRIDGE_AT))
    else:
        fills = trial.get("fills", (TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2))
        center = np.array(trial.get("focus", TRUCK_AT))
    body, axes, scale = fit_cloud(finite(place[0]), fills)
    worlds = [lay(place[step], body, axes, scale, center, stage) for step in range(place.shape[0])]
    return worlds


def replace_worlds(trial, c, direction):
    rng = np.random.default_rng(SEED + trial["number"] * 17)
    state = sample_start(trial, c, direction, POINTS, rng)
    stage = trial["stage"]
    if stage == "bridge":
        fills = (BRIDGE[0] / 2, BRIDGE[1] / 2, BRIDGE[2] / 2)
        center = BRIDGE_AT
    else:
        fills = (TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2)
        center = TRUCK_AT
    body, axes, scale = fit_cloud(state, fills)
    frames = 24
    worlds = []
    shades = []
    ages = np.zeros(len(state), dtype=int)
    for _ in range(frames):
        worlds.append(lay(state, body, axes, scale, center, stage))
        shades.append(np.clip(ages / 16.0, 0, 1).astype(float))
        state = iterate(state, c, 2)[1]
        ages = ages + 1
        dead = np.flatnonzero(~np.isfinite(state[:, 0]))
        count = min(trial["replace"], len(state))
        if trial["how"] == "oldest":
            if len(dead) >= count:
                pick = dead[:count]
            else:
                living = np.argsort(ages)
                need = count - len(dead)
                pick = np.concatenate([dead, living[-need:]]) if need else dead
        else:
            pick = rng.choice(len(state), size=count, replace=False)
        edge = trial["how"] == "edge"
        state = state.copy()
        state[pick] = sample_start(trial, c, direction, len(pick), rng, resample=True, edge=edge)
        ages[pick] = 0
    return worlds, shades


def judge_strike(row, thin):
    if row is None:
        return False
    short = max(row["height"], row["width"])
    return bool(thin and row["length"] >= 18.0 and short <= 5.5 and short < 0.22 * row["length"] and row["gap"] <= 0.5)


def judge_blast(rows):
        best = None
        seen = []
        for step in range(1, min(9, len(rows))):
            cur = rows[step]
            if cur is None:
                continue
            seen.append(cur["spread"])
            small = min(seen[:-1]) if len(seen) > 1 else None
            if small is None or small < 0.15:
                continue
            ratio = cur["spread"] / small
            short = max(cur["height"], cur["width"])
            fat = cur["length"] > 0 and short > 0.35 * max(cur["length"], 0.01)
            if ratio >= 2.5 and fat and cur["spread"] >= 8.0 and cur["distance"] <= 12.0:
                if best is None or cur["spread"] > best[2]:
                    best = (ratio, step, cur["spread"], cur["distance"])
        return best


def judge_burst(rows):
    alive0 = rows[0]["n"] if rows[0] else 0
    if alive0 == 0:
        return None
    half = None
    for step, row in enumerate(rows):
        if row is not None and row["n"] <= alive0 * 0.5:
            half = step
            break
    if half is None:
        return None
    row = rows[half]
    body = max(row["height"], row["width"])
    # A cloud of hundreds of metres has left the span. The burst that can
    # sit on the deck is still measured in tens of metres.
    if row["length"] >= 12.0 and row["length"] <= 70.0 and body >= 0.8 and body > 0.2 * row["length"] and row["n"] >= 8:
        return half, row
    return ("left", half, row) if row["length"] > 70.0 else None


def judge_smoke(row, stage):
    if stage == "bridge":
        return sheet_ok(row)
    return column_ok(row)


def judge_flame_path(worlds):
    meds = []
    for world in worlds:
        row = describe(world, "truck")
        if row is not None:
            meds.append(row["med"])
    if len(meds) < 6:
        return False, 0.0, 0.0
    meds = np.stack(meds[6:])
    if len(meds) < 3:
        return False, 0.0, 0.0
    travel = float(np.linalg.norm(np.diff(meds, axis=0), axis=1).sum())
    height = float(np.percentile(meds[:, 1], 95) - np.percentile(meds[:, 1], 5))
    center = np.median(meds, axis=0)
    over = abs(center[0]) <= 3.5 and abs(center[2]) <= 2.0 and 0.0 <= center[1] <= 7.0
    return bool(travel >= 1.2 and height >= 1.0 and over), travel, height


def judge_tongue(worlds):
    """A flame has to stand up in one frame. A spark that only jumps does not."""
    best = None
    for world in worlds[4:]:
        row = describe(world, "truck")
        if row is None:
            continue
        if best is None or row["height"] > best["height"]:
            best = row
    if best is None:
        return False, 0.0, 0.0, 0.0
    foot = float(best["med"][1]) - best["height"] / 2
    over = abs(float(best["med"][0])) <= 3.5 and abs(float(best["med"][2])) <= 2.2
    # The low end sits in the truck. A wisp up in the sky is not a flame on the target.
    rooted = -0.4 <= foot <= 1.8 and float(best["med"][1]) <= 4.5
    ok = (best["height"] >= 1.8 and best["height"] > best["length"]
          and best["height"] > best["width"] and best["spread"] >= 0.8 and over and rooted)
    return bool(ok), best["height"], best["length"], best["spread"]


def judge_column(worlds, depths):
    rows = [describe(world, "truck") for world in worlds]
    best = None
    for row in rows:
        if row is not None and (best is None or row["height"] > best["height"]):
            best = row
    top = depths >= np.percentile(depths, 60)
    bottom = depths <= np.percentile(depths, 40)
    alive = np.isfinite(worlds[-1][:, 0])
    upper = float(alive[top].mean()) if np.any(top) else 0.0
    lower = float(alive[bottom].mean()) if np.any(bottom) else 0.0
    if best is None:
        return False, None, (lower, upper, 0.0, 0.0, 0.0)
    foot = best["med"][1] - best["height"] / 2
    over = abs(float(best["med"][0])) <= 2.2 and abs(float(best["med"][2])) <= 1.4
    tall = (best["height"] >= 2.4 and best["height"] > best["length"] * 1.4
            and best["height"] > best["width"] * 1.4 and foot < 2.0 and over)
    return bool(tall), best, (lower, upper, best["height"], best["length"], best["width"])


def caption(number, title, line):
    return f"{number:03d}  {title}\n{line}"


def run_trial(number, trial):
    trial = dict(trial)
    trial["number"] = number
    family = trial.get("family", trial["kind"] if trial["kind"] in ("strike",) else "flame")
    kind = trial["kind"]
    c, direction, rim, _center = place_c(trial)
    note = f"c1={trial['c1']:+.3f} angle={trial['angle']:.2f} depth={trial['depth']:.2f} rim={rim:.3f}"
    eye, right, up, forward = camera_for(trial["stage"])
    mark = MARK["strike"] if kind == "strike" else MARK["replace"] if kind == "replace" else MARK["flame"] if family == "flame" else MARK["play"]
    key_frame = None
    reading = "none"
    detail = ""

    if kind == "strike":
        rng = np.random.default_rng(SEED + number)
        starts = sample_start(trial, c, direction, POINTS, rng)
        place = iterate(starts, c, 16)
        step, thin = strike_step(place)
        world, shade = dedup(layout_strike(place[step]), shade_along(layout_strike(place[step])))
        row = describe(world, "shot")
        passed = judge_strike(row, thin)
        reading = "strike" if passed else "none"
        if row is None:
            detail = f"step {step} empty"
            line = detail
        else:
            short = max(row["height"], row["width"])
            detail = (f"step {step}  {row['n']} pts  {row['length']:.1f} m by {short:.1f} m  "
                      f"gap {row['gap']:.2f} m  {'thin' if thin else 'not thin'}")
            line = f"{'strike' if passed else 'no strike'}   {row['length']:.0f} m by {short:.1f} m   gap {row['gap']:.1f} m"
        frame = render_frame(world, shade, "shot", eye, right, up, forward, caption(number, trial["title"], line), mark)
        frames = hold_frames(frame, 6)
        durations = [70] * 6
        key_frame = frames[0]

    elif kind == "replace":
        worlds, shades = replace_worlds(trial, c, direction)
        frames = []
        rows = []
        for i, (world, shade) in enumerate(zip(worlds, shades)):
            row = describe(world, trial["stage"])
            rows.append(row)
            if i in (0, 9, len(worlds) - 1) or i == 0:
                pass
        last = rows[-1]
        mid = rows[9]
        passed = judge_smoke(last, trial["stage"])
        reading = "smoke" if passed else "none"
        if trial["stage"] == "bridge":
            words = "low sheet" if passed else "no sheet"
            detail = (f"at 0.5 s {mid['length']:.1f}x{mid['height']:.2f}x{mid['width']:.1f}  "
                      f"at end {last['length']:.1f} m by {last['height']:.2f} m by {last['width']:.1f} m  "
                      f"scar {last['scar']}") if mid and last else "empty"
        else:
            words = "column" if passed else "no column"
            detail = (f"at 0.5 s spread {mid['spread']:.2f}  {mid['length']:.2f}x{mid['height']:.2f}x{mid['width']:.2f}  "
                      f"at end spread {last['spread']:.2f}  {last['length']:.2f} m by {last['height']:.2f} m by {last['width']:.2f} m"
                      ) if mid and last else "empty"
        line = f"{words}   {detail.split('at end ')[-1] if detail else ''}"
        line = f"{words}"
        if last:
            line = f"{words}   {last['length']:.1f} m long, {last['height']:.1f} m high"
        shown = list(range(0, len(worlds), 1))
        for i in shown:
            frames.append(render_frame(
                worlds[i], shades[i], trial["stage"], eye, right, up, forward,
                caption(number, trial["title"], line), mark,
            ))
        durations = [50] * len(frames)
        key_frame = frames[min(9, len(frames) - 1)]

    elif kind in ("column", "fuse"):
        place, depths, direction = gradient_clouds(trial, 16)
        if kind == "column":
            apply = column_map(place, direction, np.array([0.0, 0.25, 0.0]), TONGUE_H, "up")
            stage = "truck"
        else:
            apply = column_map(place, direction, np.array([-12.0, DECK_Y + 0.35, 0.0]), FUSE_LEN, "along")
            stage = "bridge"
        worlds = [apply(place[step]) for step in range(place.shape[0])]
        passed, early, extra = judge_column(worlds, depths) if kind == "column" else (False, None, None)
        if kind == "fuse":
            # A fuse passes when the deep end is still there and the shallow end has gone,
            # and the body still lies on the span.
            deep = depths <= np.percentile(depths, 40)
            shallow = depths >= np.percentile(depths, 60)
            alive = np.isfinite(worlds[-1][:, 0])
            lower = float(alive[deep].mean())
            upper = float(alive[shallow].mean())
            last = describe(worlds[-1], "bridge")
            early = describe(worlds[2], "bridge")
            on_span = last is not None and abs(last["med"][2]) < 3.0 and last["height"] < 8.0
            passed = bool(lower >= 0.45 and upper <= lower - 0.2 and on_span and early is not None and early["length"] >= 8.0)
            extra = (lower, upper, last["length"] if last else 0.0, last["height"] if last else 0.0)
        reading = "flame" if passed else "none"
        if extra is not None and kind == "column":
            lower, upper, peak, length, width = extra
            detail = (f"{peak:.1f} m high, {length:.1f} m long, {width:.1f} m wide, "
                      f"base {lower:.2f} still, crown {upper:.2f} still")
        elif extra is not None:
            lower, upper, length, height = extra
            detail = f"deep end {lower:.2f} still, far end {upper:.2f} still, {length:.1f} m by {height:.1f} m"
        else:
            detail = "empty"
        line = f"{'flame' if passed else 'no flame'}   {detail}"
        frames = []
        for step, world in enumerate(worlds):
            tone = (depths - depths.min()) / max(float(depths.max() - depths.min()), 1e-6)
            shade = np.clip((1.0 - tone) * 0.8 + step / 20.0, 0, 1)
            shade[~np.isfinite(world[:, 0])] = np.nan
            frames.append(render_frame(world, shade, stage, eye, right, up, forward, caption(number, trial["title"], line), mark))
        durations = [70] * len(frames)
        if kind == "column":
            scored = [describe(world, "truck") for world in worlds]
            key_at = max(range(len(scored)), key=lambda i: -1 if scored[i] is None else scored[i]["height"])
        else:
            key_at = min(8, len(frames) - 1)
        key_frame = frames[key_at]

    elif kind in ("tongue", "trail"):
        rng = np.random.default_rng(SEED + number)
        starts = sample_start(trial, c, direction, POINTS, rng)
        place = iterate(starts, c, 24)
        apply = tongue_map(place, np.array([0.0, 0.35, 0.0]), TONGUE_H)
        if apply is None:
            raise RuntimeError("the tongue had no finite points")
        worlds = []
        shades = []
        for step in range(place.shape[0]):
            if kind == "trail":
                parts = []
                tones = []
                for age, back in enumerate(range(step, max(-1, step - 3), -1)):
                    part = apply(place[back])
                    parts.append(part)
                    tone = np.full(len(part), age / 3.0)
                    tone[~np.isfinite(part[:, 0])] = np.nan
                    tones.append(tone)
                worlds.append(np.concatenate(parts))
                shades.append(np.concatenate(tones))
            else:
                world = apply(place[step])
                shade = np.full(len(world), min(step / 12.0, 1.0))
                shade[~np.isfinite(world[:, 0])] = np.nan
                worlds.append(world)
                shades.append(shade)
        passed, height, length, spread = judge_tongue(worlds)
        reading = "flame" if passed else "none"
        detail = f"{height:.1f} m high, {length:.1f} m long, spread {spread:.1f} m"
        line = f"{'flame' if passed else 'no flame'}   {detail}"
        frames = [
            render_frame(world, shade, "truck", eye, right, up, forward, caption(number, trial["title"], line), mark)
            for world, shade in zip(worlds, shades)
        ]
        durations = [70] * len(frames)
        scored = [describe(world, "truck") for world in worlds]
        key_at = max(range(len(scored)), key=lambda i: -1 if scored[i] is None else scored[i]["height"])
        key_frame = frames[key_at]

    elif kind == "stack":
        rng = np.random.default_rng(SEED + number)
        coal = dict(trial, c1=0.0, angle=0.6, depth=0.45, start="ball", radius=0.22, at="origin")
        tongue = dict(trial, c1=-0.12, angle=0.8, depth=0.88, start="ball", radius=0.26, at="origin")
        c_coal, dir_coal, _, _ = place_c(coal)
        c_tongue, dir_tongue, _, _ = place_c(tongue)
        place_coal = iterate(sample_start(coal, c_coal, dir_coal, 100, rng), c_coal, 20)
        place_tongue = iterate(sample_start(tongue, c_tongue, dir_tongue, 100, rng), c_tongue, 20)
        body, axes, scale = fit_cloud(finite(place_coal[0]), (2.2, 0.7, 0.8))
        coal_center = np.array([0.0, 0.85, 0.0])
        apply = tongue_map(place_tongue, np.array([0.0, 2.4, 0.0]), 2.8)
        if apply is None:
            raise RuntimeError("the tongue had no finite points")
        coal_last = describe(lay(place_coal[-1], body, axes, scale, coal_center, "truck"), "truck")
        built = []
        for step in range(place_coal.shape[0]):
            coals = lay(place_coal[step], body, axes, scale, coal_center, "truck")
            parts = [coals]
            tones = [np.clip(np.full(len(coals), 0.72), 0, 1)]
            tones[0][~np.isfinite(coals[:, 0])] = np.nan
            for age, back in enumerate(range(step, max(-1, step - 3), -1)):
                part = apply(place_tongue[back])
                parts.append(part)
                tone = np.full(len(part), age / 4.0)
                tone[~np.isfinite(part[:, 0])] = np.nan
                tones.append(tone)
            built.append((np.concatenate(parts), np.concatenate(tones)))
        passed, height, length, spread = judge_tongue([world for world, _shade in built])
        coals_stay = coal_last is not None and coal_last["spread"] >= 0.35 and coal_last["inside"]
        passed = bool(passed and coals_stay)
        reading = "flame" if passed else "none"
        coal_spread = 0.0 if coal_last is None else coal_last["spread"]
        detail = f"{height:.1f} m high, {length:.1f} m long, coals spread {coal_spread:.2f} m"
        line = f"{'flame' if passed else 'no flame'}   {detail}"
        frames = [
            render_frame(world, shade, "truck", eye, right, up, forward,
                         caption(number, trial["title"], line), mark)
            for world, shade in built
        ]
        durations = [70] * len(frames)
        scored = [describe(world, "truck") for world, _shade in built]
        key_at = max(range(len(scored)), key=lambda i: -1 if scored[i] is None else scored[i]["height"])
        key_frame = frames[key_at]

    else:
        rng = np.random.default_rng(SEED + number)
        starts = sample_start(trial, c, direction, POINTS, rng)
        steps = 18
        place = iterate(starts, c, steps)
        worlds = play_worlds(place, trial)
        rows = [describe(world, trial["stage"]) for world in worlds]
        if family == "blast":
            best = judge_blast(rows)
            passed = best is not None
            reading = "blast" if passed else "none"
            if best is None:
                spreads = [None if row is None else round(row["spread"], 1) for row in rows[:9]]
                detail = f"no jump past 8 m   spreads {spreads}"
                line = "no blast"
            else:
                ratio, step, spread, distance = best
                detail = f"x{ratio:.1f} at step {step}, spread {spread:.1f} m, median {distance:.1f} m out"
                line = f"blast   x{ratio:.1f} at step {step}, {spread:.0f} m"
            key_at = 0 if best is None else best[1]
        elif family == "burst":
            found = judge_burst(rows)
            if found is None:
                reading = "none"
                last = rows[-1]
                detail = "empty" if last is None else (
                    f"no 12 m body at half gone   step {len(rows) - 1} "
                    f"{last['length']:.1f} m by {last['height']:.1f} m, {last['n']} pts")
                line = "no burst"
                key_at = 0 if last is None else len(rows) - 1
            elif found[0] == "left":
                reading = "none"
                _, step, row = found
                detail = (f"left the span at step {step}   {row['length']:.0f} m by {row['height']:.0f} m, "
                          f"{row['n']} pts")
                line = "left the span"
                key_at = step
            else:
                reading = "burst"
                step, row = found
                detail = (f"half gone at step {step}   {row['length']:.1f} m by {row['height']:.1f} m "
                          f"by {row['width']:.1f} m, {row['n']} pts, scar {row['scar']}")
                line = f"burst   {row['length']:.0f} m at step {step}"
                key_at = step
        else:
            passed, height, length, spread = judge_tongue(worlds)
            stay = rows[-1]["n"] / max(rows[0]["n"], 1) if rows[0] and rows[-1] else 0.0
            passed = bool(passed and stay >= 0.45)
            reading = "flame" if passed else "none"
            detail = f"{height:.1f} m high, {length:.1f} m long, spread {spread:.1f} m, still {stay:.2f}"
            line = f"{'flame' if passed else 'no flame'}   {detail}"
            key_at = min(8, len(worlds) - 1)
        frames = []
        for world in worlds:
            shade = np.full(len(world), 0.25)
            good = np.isfinite(world[:, 0])
            if good.sum() > 4:
                med = np.median(world[good], axis=0)
                dist = np.linalg.norm(world[good] - med, axis=1)
                hi = np.percentile(dist, 90) if len(dist) else 1.0
                shade[good] = np.clip(dist / max(hi, 1e-3) * 0.85, 0, 1)
            shade[~good] = np.nan
            frames.append(render_frame(world, shade, trial["stage"], eye, right, up, forward,
                                       caption(number, trial["title"], line), mark))
        durations = [70] * len(frames)
        key_frame = frames[key_at]

    name = f"mandel3d_search_{number:03d}.gif"
    save_gif(frames, durations, name)
    print(f"{number:03d}  {family:<7} {trial['title']}", flush=True)
    print(f"     {note}", flush=True)
    print(f"     {detail}", flush=True)
    print(f"     reading: {reading}    {name}", flush=True)
    return dict(number=number, family=family, title=trial["title"], reading=reading, detail=detail, thumb=thumb(key_frame))


def contact_sheet(results):
    cols = 10
    cell_w, cell_h = 192, 108
    label = 16
    rows = (len(results) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label)), (0x2a, 0x34, 0x44))
    pen = ImageDraw.Draw(sheet)
    small = font_of(11)
    for i, result in enumerate(results):
        x = (i % cols) * cell_w
        y = (i // cols) * (cell_h + label)
        sheet.paste(result["thumb"], (x, y))
        ink = (0xff, 0xf6, 0xea) if result["reading"] != "none" else (0xb7, 0xc4, 0xc8)
        pen.text((x + 4, y + cell_h + 1), f"{result['number']:03d} {result['reading']}", fill=ink, font=small)
    path = OUTPUT / "mandel3d_search_sheet.png"
    sheet.save(path)
    return path


def selected_ids():
    args = sys.argv[1:]
    if not args:
        return list(range(1, len(TRIALS) + 1))
    if args[0] == "sample":
        return [1, 15, 21, 25, 41, 50, 63, 71, 81, 87, 91, 95, 99]
    if len(args) == 2:
        lo, hi = int(args[0]), int(args[1])
        return list(range(lo, hi + 1))
    return [int(arg) for arg in args]


def main():
    if len(TRIALS) != 100:
        raise SystemExit(f"expected 100 trials, found {len(TRIALS)}")
    OUTPUT.mkdir(exist_ok=True)
    ids = selected_ids()
    print(f"{len(ids)} trials. Pictures in {OUTPUT}", flush=True)
    results = []
    log = []
    for number in ids:
        trial = TRIALS[number - 1]
        try:
            result = run_trial(number, trial)
        except Exception as exc:
            print(f"{number:03d}  FAILED  {trial['title']}: {exc}", flush=True)
            result = dict(number=number, family=trial.get("family", trial["kind"]), title=trial["title"],
                          reading="failed", detail=str(exc), thumb=Image.new("RGB", (192, 108), (40, 20, 20)))
        results.append(result)
        log.append(f"{result['number']:03d}  {result['family']:<7} {result['reading']:<7} {result['title']}  |  {result['detail']}")
    counts = {}
    for result in results:
        counts[result["reading"]] = counts.get(result["reading"], 0) + 1
    print("\n" + "\n".join(log), flush=True)
    summary = "  ".join(f"{name} {count}" for name, count in sorted(counts.items()))
    print(f"\n{summary}", flush=True)
    if ids == list(range(1, 101)):
        path = contact_sheet(results)
        report = OUTPUT / "mandel3d_search.txt"
        report.write_text("\n".join(log) + "\n\n" + summary + "\n", encoding="utf-8")
        print(f"Sheet {path.name}", flush=True)
        print(f"Notes {report.name}", flush=True)


if __name__ == "__main__":
    main()
