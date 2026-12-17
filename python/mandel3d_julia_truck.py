"""3D Mandelbrot experiment: six Julia sets, laid on a truck and on a bridge.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from a chosen point, not from (0, 0, 0)

A Julia set fixes c and varies the start. Each variant is one c and one cloud
of starting points. The same points are laid into the truck and onto the deck,
in one frame, from 40 m. The two long axes of the start fill that silhouette.
An axis thinner than FLAT times the long axis stays THICK metres, so a ring
stays a ring and a line stays a line.

A point leaves when its orbit flies past FAR. The script prints the step where
half the points are gone, the step where 90% are gone, and the size of what
remains. Each entry of VARIANTS gives one animation, mandel3d_julia_01.gif
and so on.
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
ANGLE = 0.6                 # direction from the axis to the rim, in radians
POINTS = 180
FAR = 8.0                  # past this length the orbit has flown off
STEPS = 18
INSIDE_ITER = 300
FLAT = 0.08                # an axis this small beside the long one is the thin axis
THICK = 0.45               # metres kept for that thin axis

TRUCK = (6.0, 2.0, 2.5)            # length, width, height
BRIDGE = (30.0, 4.0, 3.0)
DECK_Y = 4.0
DECK_THICK = 0.45

FOV = 60.0
ELEVATION = 14.0
DISTANCE = 40.0
WIDTH, HEIGHT = 640, 360
FRAME_MS = 70
HOLD = 4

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

# depth is 1 at the rim. start is where the cloud of starting points sits.
VARIANTS = [
    ("inside, ball at 0", dict(c1=0.0, depth=0.60, start="ball", radius=0.45, at="origin")),
    ("near the rim, a ring", dict(c1=0.0, depth=0.99, start="ring", radius=0.45, at="origin")),
    ("outside, ball at 0", dict(c1=0.0, depth=1.15, start="ball", radius=0.50, at="origin")),
    ("three bodies, ball at 0", dict(c1=-0.125, depth=0.99, start="ball", radius=0.50, at="origin")),
    ("three bodies, ball at c", dict(c1=-0.125, depth=1.08, start="ball", radius=0.28, at="c")),
    ("left side, a line", dict(c1=-0.45, depth=0.99, start="line", radius=0.90, at="origin")),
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


def place_c(spec, direction):
    """The fixed c of this Julia set: on the ray from the c1 axis toward the rim."""
    center = np.array([spec["c1"], 0.0, 0.0])
    rim = find_rim(center, direction)
    return center + spec["depth"] * rim * direction, rim


def starting_points(spec, c, direction, number):
    """The cloud of starts. A ball, a ring across the rim direction, or a line along it."""
    rng = np.random.default_rng(number)
    radius = spec["radius"]
    if spec["at"] == "c":
        center = c
    else:
        center = np.zeros(3)
    if spec["start"] == "ball":
        points = rng.normal(size=(POINTS, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        return center + points * radius * rng.random((POINTS, 1)) ** (1 / 3)
    if spec["start"] == "ring":
        helper = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(helper, direction)) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        across = np.cross(direction, helper)
        across /= np.linalg.norm(across)
        around = np.cross(direction, across)
        angle = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
        return center + radius * (np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * around)
    along = np.linspace(-radius, radius, POINTS)[:, None] * direction
    return center + along


def orbits(starts, c):
    """place[step, point] begins with the start itself. life is the first step that has flown off."""
    count = len(starts)
    a, b, z = starts[:, 0].copy(), starts[:, 1].copy(), starts[:, 2].copy()
    place = np.empty((STEPS, count, 3))
    place[0] = starts
    for step in range(1, STEPS):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        flown = ~(np.isfinite(a) & (a * a + b * b + z * z < FAR * FAR))
        a[flown] = b[flown] = z[flown] = np.nan
        place[step] = np.stack([a, b, z], axis=1)
    finite = np.isfinite(place[:, :, 0])
    life = np.empty(count, dtype=int)
    for i in range(count):
        left = np.where(~finite[:, i])[0]
        life[i] = int(left[0]) if len(left) else STEPS
    return place, life


def fit_start(starts):
    """Axes of the starting cloud. Later steps are measured in this frame, so a jump stays a jump."""
    body = np.median(starts, axis=0)
    sample = starts - body
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    half = np.percentile(np.abs(sample @ axes), 90, axis=0)
    return body, axes, np.maximum(half, 1e-4)


def axis_scales(half, fills):
    """Metres per fractal unit along each axis of the start.

    A thin axis keeps the long axis's scale. Dividing by its tiny width would
    turn a later wobble into a tower.
    """
    long_scale = fills[0] / half[0]
    scale = np.empty(3)
    for k in range(3):
        scale[k] = long_scale if half[k] < FLAT * half[0] else fills[k] / half[k]
    return scale


def scenes():
    """Truck and bridge side by side, the comparison frame of the previous test."""
    truck_center = np.array([-26.0, TRUCK[2] / 2, 0.0])
    bridge_center = np.array([12.0, DECK_Y + THICK / 2, 0.0])
    look = np.array([-6.0, 2.6, 0.0])
    parts = [("truck", truck_center, TRUCK), ("bridge", bridge_center, BRIDGE)]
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

    def index(ix, iy, iz):
        return ix * 4 + iy * 2 + iz

    for ix, iy, iz, axis in (
        (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 0, 1, 1),
        (0, 0, 0, 2), (1, 0, 0, 2), (0, 1, 0, 2), (1, 1, 0, 2),
    ):
        bit = (4, 2, 1)[axis]
        draw_segment(plot, corners[index(ix, iy, iz)], corners[index(ix, iy, iz) ^ bit],
                     eye, right, up, forward, color, 1.1)


def deck_and_piers(plot, center_x, eye, right, up, forward):
    deck = np.array([center_x, DECK_Y - DECK_THICK / 2, 0.0])
    box_wire(plot, deck, (BRIDGE[0], BRIDGE[1], DECK_THICK), eye, right, up, forward, DECK_EDGE)
    for pier_x in (center_x - 12.0, center_x + 12.0):
        pier = np.array([pier_x, DECK_Y / 2, 0.0])
        box_wire(plot, pier, (0.8, 1.0, DECK_Y), eye, right, up, forward, DECK_EDGE)


def draw_ground(plot, eye, right, up, forward):
    for x in range(-60, 61, 10):
        draw_segment(plot, np.array([x, 0.0, -30.0]), np.array([x, 0.0, 25.0]),
                     eye, right, up, forward, GROUND_LINE, 0.4)
    for z in range(-30, 26, 10):
        draw_segment(plot, np.array([-60.0, 0.0, z]), np.array([60.0, 0.0, z]),
                     eye, right, up, forward, GROUND_LINE, 0.4)
    road = np.array([[-50.0, 0.04, -2.6], [50.0, 0.04, -2.6], [50.0, 0.04, 2.6], [-50.0, 0.04, 2.6]])
    if np.all((road - eye) @ forward > 0.4):
        px, py, _ = project(road, eye, right, up, forward)
        plot.fill(px, py, color=ROAD, zorder=0)


def world_at(place, body, axes, half, parts, life, step):
    """Droplets still in the orbit, tagged 0 for the truck and 1 for the bridge."""
    alive = (step < life) & np.isfinite(place[step, :, 0])
    chosen = place[step, alive]
    if len(chosen) == 0:
        empty = np.zeros((0, 3))
        return empty, np.zeros(0, dtype=int)
    local = (chosen - body) @ axes
    clouds = []
    tags = []
    for name, center, size in parts:
        if name == "truck":
            fills = (size[0] / 2, size[2] / 2, size[1] / 2)
        else:
            fills = (size[0] / 2, size[1] / 2, size[2] / 2)
        scale = axis_scales(half, fills)
        if name == "truck":
            world = np.column_stack([
                center[0] + local[:, 0] * scale[0],
                center[1] + local[:, 1] * scale[1],
                center[2] + local[:, 2] * scale[2],
            ])
        else:
            world = np.column_stack([
                center[0] + local[:, 0] * scale[0],
                center[1] + local[:, 2] * scale[2],
                center[2] + local[:, 1] * scale[1],
            ])
        clouds.append(world)
        tags.append(np.full(len(world), 0 if name == "truck" else 1))
    return np.concatenate(clouds), np.concatenate(tags)


def shape_line(world, tags):
    """Truck spread, and the bridge mark's length and height."""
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
    spread = radius(trucks)
    size = band(bridges)
    truck = "truck —" if spread is None else f"truck spread {spread:.1f} m"
    if size is None:
        bridge = "bridge —"
    else:
        bridge = f"bridge {size[0]:.0f} m long, {size[1]:.1f} m high"
    return f"{truck}    {bridge}"


def gone_steps(life_steps):
    """First 1-based step at which half, and 90%, have flown off. None if they have not."""
    half = most = None
    for step in range(STEPS + 1):
        left = np.sum(life_steps <= step)
        if half is None and left >= len(life_steps) / 2:
            half = step + 1
        if most is None and left >= len(life_steps) * 0.9:
            most = step + 1
            break
    return half, most


def life_line(half_step, most_step):
    half = "half stay" if half_step is None else f"half gone at step {half_step}"
    most = "90% stay" if most_step is None else f"90% at step {most_step}"
    return f"{half}    {most}"


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, place, body, axes, half, life, half_step, most_step):
    parts, look = scenes()
    eye, right, up, forward = camera(look, DISTANCE)
    end = STEPS if most_step is None else min(max(most_step + 3, 8), STEPS)
    shown = list(range(end)) + [end - 1] * HOLD
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    frames = []
    report_at = {}
    watch = {1, end}
    if half_step is not None:
        watch.add(half_step)
    if most_step is not None:
        watch.add(most_step)
    for step in shown:
        world, tags = world_at(place, body, axes, half, parts, life, step)
        if step + 1 in watch and step + 1 not in report_at:
            report_at[step + 1] = (int(np.sum(life > step)), shape_line(world, tags))
        plot.clear()
        plot.set_facecolor(SKY)
        plot.set_xlim(0, WIDTH)
        plot.set_ylim(0, HEIGHT)
        plot.axis("off")
        draw_ground(plot, eye, right, up, forward)
        for name, center, size in parts:
            if name == "truck":
                box_wire(plot, center, size, eye, right, up, forward, TRUCK_EDGE)
            else:
                deck_and_piers(plot, center[0], eye, right, up, forward)
        if len(world):
            px, py, z = project(world, eye, right, up, forward)
            keep = z > 0.4
            age = np.clip(np.full(keep.sum(), step) / max(end - 1, 1), 0, 1)
            colors = heat(age)
            colors[:, 3] = 0.82
            diameter = (0.55 * (1.15 - 0.4 * age)) / z[keep] * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            area = (diameter * 72 / 100) ** 2
            order = np.argsort(z[keep])[::-1]
            plot.scatter(px[keep][order], py[keep][order], s=area[order],
                         c=colors[order], linewidths=0, zorder=3)
        caption = f"{number:02d}  {title}\n{life_line(half_step, most_step)}\n{shape_line(world, tags)}"
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_julia_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    print(f"julia {number:02d}  {title:<28} {len(frames) * FRAME_MS / 1000:4.1f} s   {name.name}")
    for step in sorted(report_at):
        count, line = report_at[step]
        print(f"    step {step:2d}   {count:3d} droplets   {line}")
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
OUTPUT.mkdir(exist_ok=True)
print(f"Six Julia sets. Each picture is the truck and the bridge from {DISTANCE:.0f} m.")
for number, (title, spec) in enumerate(VARIANTS, start=1):
    c, rim = place_c(spec, direction)
    starts = starting_points(spec, c, direction, number)
    place, life = orbits(starts, c)
    body, axes, half = fit_start(starts)
    half_step, most_step = gone_steps(life)
    still = int(np.sum(life == STEPS))
    where = "at c" if spec["at"] == "c" else "at 0"
    print(f"\n{title}")
    print(f"  c1={spec['c1']}, depth={spec['depth']}, rim={rim:.3f}, "
          f"c=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})")
    print(f"  start: {spec['start']} radius {spec['radius']} {where}. "
          f"Half-widths {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}. Still at step {STEPS}: {still}")
    render(number, title, place, body, axes, half, life, half_step, most_step)
print("\nSaved in", OUTPUT)
