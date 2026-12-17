"""3D Mandelbrot experiment: one dying cloud, laid on a truck and on a bridge.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

The cloud sits just outside the rim at c1 = 0, where a sequence has one body.
Depths run from DEPTH_FROM to DEPTH_TO. A point is removed the first time it
is more than GONE from the body, and it does not come back. The cloud is a
sheet. On a truck the sheet stands up, fitted to the truck's length and height.
On a bridge it lies on the deck, fitted to the span's length and width. The
thin axis stays THICK metres either way.

The camera uses the chase camera's vertical field, 60 degrees. DISTANCE is
how far it stands from the look point, in metres. Variant 6 plays the same
picture as variant 5 in 0.6 seconds, the gap before the next shot.

Each entry of VARIANTS gives one animation, mandel3d_truck_bridge_01.gif and
so on. The script prints the step where half the points are gone, the step
where 90% are gone, and the size of what remains.
Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"

T = 0.3
C1 = 0.0
ANGLE = 0.6                 # direction from the axis to the rim, in radians
DEPTH_FROM = 1.02          # 1 = the rim, more than 1 = outside
DEPTH_TO = 1.20
TANGENT = 0.025            # radius of the cloud across the rim direction
POINTS = 180
GONE = 1.0                 # a point this far from the body has left, and stays gone
THICK = 0.45               # metres. The cloud is a sheet; this is its thin axis, not stretched to the box
FAR = 8.0                  # past this length the sequence has flown off
STEPS = 24
INSIDE_ITER = 300

# Metres. The truck box and the bridge band are the volumes the cloud is laid into.
TRUCK = (6.0, 2.0, 2.5)            # length, width, height
BRIDGE = (30.0, 4.0, 3.0)          # length, width, height of one scar
DECK_Y = 4.0                       # top of the deck
DECK_THICK = 0.45

FOV = 60.0                  # vertical field, degrees, the same as the chase camera
ELEVATION = 14.0            # degrees above the look point
WIDTH, HEIGHT = 640, 360    # 16:9
FRAME_MS = 70
HOLD = 4
FAST_SECONDS = 0.6
FAST_FRAMES = 12
FAST_MS = 50

# Dry palette: heat white, sand, grey. Early steps are hot.
PALETTE = [
    (0.00, "#fff6ea"),
    (0.30, "#f0d2a4"),
    (0.55, "#d4924a"),
    (0.78, "#8a6a48"),
    (1.00, "#4a4038"),
]
SKY = "#3e4e64"
GROUND_LINE = "#8b9984"
ROAD = "#2a3228"
TRUCK_EDGE = "#d9c7a4"
DECK_EDGE = "#b7c4c8"
TEXT = "#f4efe6"

VARIANTS = [
    ("truck from 40 m", dict(kind="truck", distance=40.0)),
    ("truck from 15 m", dict(kind="truck", distance=15.0)),
    ("bridge from 40 m", dict(kind="bridge", distance=40.0)),
    ("three scars from 40 m", dict(kind="three", distance=40.0)),
    ("truck and bridge from 40 m", dict(kind="both", distance=40.0)),
    ("both in 0.6 s", dict(kind="both", distance=40.0, fast=True)),
]


def find_rim(center, direction):
    """Distance from center to the last point along direction still inside the set."""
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
        low, high = (middle, high) if is_inside(center + middle * direction) else (low, middle)
    return low


def make_cloud(center, direction, rim):
    """Points just outside the rim. The offset stays across the rim direction, so the depth holds."""
    up = np.array([1.0, 0.0, 0.0])
    side = np.cross(direction, up)
    side /= np.linalg.norm(side)
    rng = np.random.default_rng(1)
    depths = rng.uniform(DEPTH_FROM, DEPTH_TO, POINTS)
    angle = rng.random(POINTS) * 2 * np.pi
    radius = TANGENT * np.sqrt(rng.random(POINTS))
    cloud = np.zeros((POINTS, 3))
    for i in range(POINTS):
        across = np.cos(angle[i]) * up + np.sin(angle[i]) * side
        cloud[i] = depths[i] * rim * direction + radius[i] * across
    return center + cloud


def orbits(cloud):
    """place[step, point] and the first step at which that point has left."""
    count = len(cloud)
    c1, c2, c3 = cloud[:, 0], cloud[:, 1], cloud[:, 2]
    a = np.zeros(count)
    b = np.zeros(count)
    z = np.zeros(count)
    place = np.empty((STEPS, count, 3))
    for step in range(STEPS):
        a, b, z = (a * a - b * b - z * z + c1,
                   2 * a * b - T * z * z + c2,
                   2 * a * z + T * b * z + c3)
        flown = ~(np.isfinite(a) & (a * a + b * b + z * z < FAR * FAR))
        a[flown] = b[flown] = z[flown] = np.nan
        place[step] = np.stack([a, b, z], axis=1)
    body = np.nanmedian(place[3], axis=0)
    distance = np.linalg.norm(place - body, axis=2)
    life = np.empty(count, dtype=int)
    for i in range(count):
        left = np.where(~np.isfinite(distance[:, i]) | (distance[:, i] > GONE))[0]
        life[i] = int(left[0]) if len(left) else STEPS
    return place, body, life


def fit_axes(place, body, life):
    """Principal axes of the early cloud, and the half-width of each, in fractal units."""
    early = []
    for step in range(8):
        alive = (step < life) & np.isfinite(place[step, :, 0])
        early.append(place[step, alive] - body)
    sample = np.concatenate(early)
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    coords = sample @ axes
    half = np.percentile(np.abs(coords), 90, axis=0)
    return axes, np.maximum(half, 1e-4)


# Filled in once the cloud has been run. world_at reads it.
life = None


def scenes(kind):
    """Each scene is a list of (name, center, size, phase, look)."""
    truck_center = np.array([0.0, TRUCK[2] / 2, 0.0])
    bridge_center = np.array([0.0, DECK_Y + THICK / 2, 0.0])
    if kind == "truck":
        look = truck_center.copy()
        parts = [("truck", truck_center, TRUCK, 0)]
    elif kind == "bridge":
        look = np.array([0.0, 3.2, 0.0])
        parts = [("bridge", bridge_center, BRIDGE, 0)]
    elif kind == "three":
        look = np.array([0.0, 3.2, 0.0])
        parts = [
            ("bridge", bridge_center + np.array([-30.0, 0.0, 0.0]), BRIDGE, 0),
            ("bridge", bridge_center + np.array([0.0, 0.0, 0.0]), BRIDGE, 6),
            ("bridge", bridge_center + np.array([30.0, 0.0, 0.0]), BRIDGE, 11),
        ]
    else:
        truck_center = np.array([-26.0, TRUCK[2] / 2, 0.0])
        bridge_center = np.array([12.0, DECK_Y + THICK / 2, 0.0])
        look = np.array([-6.0, 2.6, 0.0])
        parts = [
            ("truck", truck_center, TRUCK, 0),
            ("bridge", bridge_center, BRIDGE, 0),
        ]
    return parts, look


def camera(look, distance):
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
    z = rel @ forward
    x = (rel @ right) / z * (1 / np.tan(np.radians(FOV) / 2) / (WIDTH / HEIGHT))
    y = (rel @ up) / z * (1 / np.tan(np.radians(FOV) / 2))
    px = (x * 0.5 + 0.5) * WIDTH
    py = (y * 0.5 + 0.5) * HEIGHT
    return px, py, z


def draw_segment(plot, p, q, eye, right, up, forward, color, width=1.0):
    near = 0.4
    zp = (p - eye) @ forward
    zq = (q - eye) @ forward
    if zp < near and zq < near:
        return
    if zp < near or zq < near:
        if zp < near:
            share = (near - zp) / (zq - zp)
            p = p + share * (q - p)
        else:
            share = (near - zq) / (zp - zq)
            q = q + share * (p - q)
    px, py, _ = project(np.stack([p, q]), eye, right, up, forward)
    # A line that passes the camera projects to a streak across the whole frame.
    if max(abs(px[0]), abs(px[1])) > WIDTH * 1.4 or max(abs(py[0]), abs(py[1])) > HEIGHT * 1.4:
        return
    plot.plot([px[0], px[1]], [py[0], py[1]], color=color, linewidth=width, solid_capstyle="round")


def box_wire(plot, center, size, eye, right, up, forward, color):
    hx, hy, hz = size[0] / 2, size[2] / 2, size[1] / 2
    cx, cy, cz = center
    corners = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                corners.append(np.array([cx + x, cy + y, cz + z]))
    # length x, height y, width z. Corners indexed by (x sign, y sign, z sign).
    def index(ix, iy, iz):
        return ix * 4 + iy * 2 + iz
    for ix, iy, iz, axis in (
        (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 0, 1, 1),
        (0, 0, 0, 2), (1, 0, 0, 2), (0, 1, 0, 2), (1, 1, 0, 2),
    ):
        a = corners[index(ix, iy, iz)]
        step = np.zeros(3)
        step[axis] = 1
        # neighbor flips the bit of that axis: x is bit 2, y bit 1, z bit 0
        bit = (4, 2, 1)[axis]
        b = corners[index(ix, iy, iz) ^ bit]
        draw_segment(plot, a, b, eye, right, up, forward, color, 1.1)


def deck_and_piers(plot, center_x, eye, right, up, forward):
    deck = np.array([center_x, DECK_Y - DECK_THICK / 2, 0.0])
    box_wire(plot, deck, (BRIDGE[0], BRIDGE[1], DECK_THICK), eye, right, up, forward, DECK_EDGE)
    for pier_x in (center_x - 12.0, center_x + 12.0):
        pier = np.array([pier_x, DECK_Y / 2, 0.0])
        box_wire(plot, pier, (0.8, 1.0, DECK_Y), eye, right, up, forward, DECK_EDGE)


def draw_ground(plot, eye, right, up, forward, x_span):
    y = 0.0
    for x in range(-60, 61, 10):
        draw_segment(plot, np.array([x, y, -30.0]), np.array([x, y, 25.0]),
                     eye, right, up, forward, GROUND_LINE, 0.4)
    for z in range(-30, 26, 10):
        draw_segment(plot, np.array([-60.0, y, z]), np.array([60.0, y, z]),
                     eye, right, up, forward, GROUND_LINE, 0.4)
    road = np.array([
        [x_span[0], 0.04, -2.6],
        [x_span[1], 0.04, -2.6],
        [x_span[1], 0.04, 2.6],
        [x_span[0], 0.04, 2.6],
    ])
    z = (road - eye) @ forward
    if np.all(z > 0.4):
        px, py, _ = project(road, eye, right, up, forward)
        plot.fill(px, py, color=ROAD, zorder=0)


def world_at(place, body, axes, half, parts, step):
    """All droplets of every part, and a tag for which object each belongs to."""
    clouds = []
    tags = []
    used_steps = []
    for name, center, size, phase in parts:
        fractal_step = step + phase
        if fractal_step < 0 or fractal_step >= STEPS:
            continue
        alive = (fractal_step < life) & np.isfinite(place[fractal_step, :, 0])
        chosen = place[fractal_step, alive]
        if len(chosen) == 0:
            continue
        local = (chosen - body) @ axes
        # The third axis is almost nothing (a sheet). Keep it thin, or it becomes a post.
        local[:, 2] = np.clip(local[:, 2], -3 * half[2], 3 * half[2])
        if name == "truck":
            # The sheet faces the camera: length and height are the two real axes.
            scale = np.array([(size[0] / 2) / half[0], (size[2] / 2) / half[1], (THICK / 2) / half[2]])
            world = np.column_stack([
                center[0] + local[:, 0] * scale[0],
                center[1] + local[:, 1] * scale[1],
                center[2] + local[:, 2] * scale[2],
            ])
        else:
            # The sheet lies on the deck: length and width are the two real axes.
            scale = np.array([(size[0] / 2) / half[0], (size[1] / 2) / half[1], (THICK / 2) / half[2]])
            world = np.column_stack([
                center[0] + local[:, 0] * scale[0],
                center[1] + local[:, 2] * scale[2],
                center[2] + local[:, 1] * scale[1],
            ])
        clouds.append(world)
        tags.append(np.full(len(world), 0 if name == "truck" else 1))
        used_steps.append(np.full(len(world), fractal_step))
    if not clouds:
        empty = np.zeros((0, 3))
        return empty, np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.concatenate(clouds), np.concatenate(tags), np.concatenate(used_steps)


def shape_line(world, tags, kind):
    """One line: truck spread, or bridge length and height, of the points still there."""
    def radius(points):
        if len(points) < 5:
            return None
        middle = np.median(points, axis=0)
        return float(np.percentile(np.linalg.norm(points - middle, axis=1), 90))

    def band(points):
        if len(points) < 5:
            return None
        length = float(np.percentile(points[:, 0], 95) - np.percentile(points[:, 0], 5))
        height = float(np.percentile(points[:, 1], 95) - np.percentile(points[:, 1], 5))
        return length, height

    trucks = world[tags == 0] if len(world) else world
    bridges = world[tags == 1] if len(world) else world
    parts = []
    if kind in ("truck", "both"):
        spread = radius(trucks)
        parts.append("truck spread —" if spread is None else f"truck spread {spread:.1f} m")
    if kind in ("bridge", "three", "both"):
        size = band(bridges)
        if size is None:
            parts.append("bridge band —")
        elif kind == "three":
            one = []
            for place in (-30.0, 0.0, 30.0):
                group = bridges[np.abs(bridges[:, 0] - place) < 15]
                scar = band(group)
                if scar is not None:
                    one.append(scar[0])
            scar_length = float(np.median(one)) if one else 0.0
            parts.append(f"one scar {scar_length:.0f} m, the three span {size[0]:.0f} m, {size[1]:.1f} m high")
        else:
            parts.append(f"bridge {size[0]:.0f} m long, {size[1]:.1f} m high")
    return "   ".join(parts)


def gone_steps(life_steps):
    """First 1-based step at which half, and 90%, of the points have left."""
    half = most = len(life_steps)
    for step in range(STEPS + 1):
        left = np.sum(life_steps <= step)
        if half == len(life_steps) and left >= len(life_steps) / 2:
            half = step + 1
        if left >= len(life_steps) * 0.9:
            most = step + 1
            break
    return half, most


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, changes, place, body, axes, half, half_step, most_step):
    kind = changes["kind"]
    parts, look = scenes(kind)
    eye, right, up, forward = camera(look, changes["distance"])
    last = min(most_step + 4, STEPS - 1)
    if changes.get("fast"):
        shown = [int(round(v)) for v in np.linspace(0, last, FAST_FRAMES)]
        frame_ms = FAST_MS
    else:
        shown = list(range(0, last + 1)) + [last] * HOLD
        frame_ms = FRAME_MS

    x_span = (-50.0, 50.0)
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    frames = []
    report_at = {}
    for frame_index, step in enumerate(shown):
        world, tags, used = world_at(place, body, axes, half, parts, step)
        if step + 1 in (1, half_step, most_step) and step + 1 not in report_at:
            report_at[step + 1] = (int((used < STEPS).sum()) if len(used) else 0,
                                   shape_line(world, tags, kind))
        plot.clear()
        plot.set_facecolor(SKY)
        plot.set_xlim(0, WIDTH)
        plot.set_ylim(0, HEIGHT)
        plot.axis("off")
        draw_ground(plot, eye, right, up, forward, x_span)
        for name, center, size, _phase in parts:
            if name == "truck":
                box_wire(plot, center, size, eye, right, up, forward, TRUCK_EDGE)
            else:
                deck_and_piers(plot, center[0], eye, right, up, forward)
        if len(world):
            px, py, z = project(world, eye, right, up, forward)
            keep = z > 0.4
            age = np.clip(used / max(most_step, 1), 0, 1)
            colors = heat(age)
            colors[:, 3] = 0.82
            diameter = (0.55 * (1.1 - 0.45 * age)) / z * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            area = (diameter * 72 / 100) ** 2
            order = np.argsort(z[keep])[::-1]          # far droplets first
            plot.scatter(px[keep][order], py[keep][order], s=area[keep][order],
                         c=colors[keep][order], linewidths=0, zorder=3)
        remain = int(np.sum(life > step))
        # Three copies share the cloud, so the count above is one copy. Say so in the caption.
        caption = (f"{number:02d}  {title}\n"
                   f"half gone at step {half_step}    90% at step {most_step}\n"
                   f"{shape_line(world, tags, kind)}")
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_truck_bridge_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    seconds = len(frames) * frame_ms / 1000
    print(f"truck-bridge {number:02d}  {title:<28} {seconds:4.1f} s   {name.name}")
    for step in (1, half_step, most_step):
        if step in report_at:
            count, line = report_at[step]
            print(f"    step {step:2d}   {count:3d} droplets   {line}")
    return name


center = np.array([C1, 0.0, 0.0])
direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
rim = find_rim(center, direction)
cloud = make_cloud(center, direction, rim)
place, body, life = orbits(cloud)
axes, half = fit_axes(place, body, life)
half_step, most_step = gone_steps(life)
still = int(np.sum(life == STEPS))

OUTPUT.mkdir(exist_ok=True)
print(f"Rim at c1 = {C1}: {rim:.4f} from the axis")
print(f"Cloud: {POINTS} points, depths {DEPTH_FROM} to {DEPTH_TO}, across the rim by at most {TANGENT}")
print(f"A point leaves at {GONE} from the body. Half are gone at step {half_step}, "
      f"90% at step {most_step}. Still there at step {STEPS}: {still}")
print(f"Early cloud half-widths along its three axes: {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}")
for number, (title, changes) in enumerate(VARIANTS, start=1):
    render(number, title, changes, place, body, axes, half, half_step, most_step)
print("Saved in", OUTPUT)
