"""3D Mandelbrot experiment: Julia set 01, the hit that shrinks to a dot.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  with c fixed and the start a ball at 0

This is the set from mandel3d_julia_01. c1 = 0, depth 0.60, a ball of radius
0.45 centred at 0. All 180 points stay through step 18. The same fit as
mandel3d_julia_truck.py: principal axes of the start, a thin axis kept at the
long axis's scale. On the truck the sheet stands up in the 6 x 2 x 2.5 m box.
On the bridge it lies on the deck.

The camera is the chase field, 60 degrees vertical, 14 degrees above the look
point, 640 x 360. Six animations, mandel3d_julia_dot_01.gif and so on.

1. Truck from 40 m, the full shrink, 1.5 s.
2. The same truck from 15 m.
3. Bridge from 40 m, the 30 m fill collapsing onto the deck.
4. Truck from 15 m, the full shrink in 0.5 s.
5. Truck and bridge together from 40 m.
6. Truck from 15 m, until the spread first drops under 0.5 m, then that dot
   held for 0.5 s.

The script prints, for each picture, the step where the truck spread first
drops under 1 m and under 0.5 m, the step where the bridge length first drops
under 2 m, and how far the median of the remaining points sits from the truck
centre or from the point on the deck where the fill began.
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
DEPTH = 0.60               # 1 is the rim. Julia set 01 sits inside
RADIUS = 0.45
POINTS = 180
SEED = 1                    # variant 01 in mandel3d_julia_truck.py
FAR = 8.0                  # past this length the orbit has flown off
STEPS = 18
INSIDE_ITER = 300
FLAT = 0.08                # an axis this small beside the long one is the thin axis
THICK = 0.45               # metres. The bridge sheet is centred this far above the deck

TRUCK = (6.0, 2.0, 2.5)            # length, width, height
BRIDGE = (30.0, 4.0, 3.0)          # length, width, height of the scar, on the deck
DECK_Y = 4.0
DECK_THICK = 0.45

UNDER_METRE = 1.0           # truck spread first under this
UNDER_DOT = 0.5             # and under this. Picture 6 holds that frame
BRIDGE_SHORT = 2.0          # bridge length first under this

FOV = 60.0                  # vertical field, degrees, the chase camera
ELEVATION = 14.0            # degrees above the look point
WIDTH, HEIGHT = 640, 360
FULL_SECONDS = 1.5
GAP_SECONDS = 0.5           # the gap before the next shot
HOLD_SECONDS = 0.5          # picture 6 holds the dot this long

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
    ("truck from 40 m", dict(kind="truck", distance=40.0, pace="full")),
    ("truck from 15 m", dict(kind="truck", distance=15.0, pace="full")),
    ("bridge from 40 m", dict(kind="bridge", distance=40.0, pace="full")),
    ("truck from 15 m, 0.5 s", dict(kind="truck", distance=15.0, pace="gap")),
    ("truck and bridge from 40 m", dict(kind="both", distance=40.0, pace="full")),
    ("truck from 15 m, held", dict(kind="truck", distance=15.0, pace="held")),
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


def starting_ball():
    """The ball of Julia set 01. Same draw as variant 01 of mandel3d_julia_truck.py."""
    rng = np.random.default_rng(SEED)
    points = rng.normal(size=(POINTS, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    return points * RADIUS * rng.random((POINTS, 1)) ** (1 / 3)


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


def lay_truck(place, body, axes, half, center):
    """The sheet standing up: length, height, width of the truck box."""
    local = (place - body) @ axes
    scale = axis_scales(half, (TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2))
    world = np.stack([
        center[0] + local[:, :, 0] * scale[0],
        center[1] + local[:, :, 1] * scale[1],
        center[2] + local[:, :, 2] * scale[2],
    ], axis=2)
    return world, scale


def lay_bridge(place, body, axes, half, center):
    """The sheet on the deck: length and width of the scar, height the third axis."""
    local = (place - body) @ axes
    scale = axis_scales(half, (BRIDGE[0] / 2, BRIDGE[1] / 2, BRIDGE[2] / 2))
    world = np.stack([
        center[0] + local[:, :, 0] * scale[0],
        center[1] + local[:, :, 2] * scale[2],
        center[2] + local[:, :, 1] * scale[1],
    ], axis=2)
    return world, scale


def scenes(kind):
    """Truck alone, bridge alone, or the two side by side. Each part is (name, center, size)."""
    if kind == "truck":
        truck = np.array([0.0, TRUCK[2] / 2, 0.0])
        return [("truck", truck, TRUCK)], truck.copy()
    if kind == "bridge":
        bridge = np.array([0.0, DECK_Y + THICK / 2, 0.0])
        return [("bridge", bridge, BRIDGE)], np.array([0.0, 3.2, 0.0])
    truck = np.array([-26.0, TRUCK[2] / 2, 0.0])
    bridge = np.array([12.0, DECK_Y + THICK / 2, 0.0])
    return [("truck", truck, TRUCK), ("bridge", bridge, BRIDGE)], np.array([-6.0, 2.6, 0.0])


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


def durations_for(count, seconds):
    """Milliseconds per frame, summing to the asked-for length.

    A GIF stores the delay in hundredths of a second, so each frame is a
    multiple of 10 ms. Anything finer is truncated on save.
    """
    total = int(round(seconds * 1000))
    total -= total % 10
    tenths = total // 10
    base, extra = divmod(tenths, count)
    return [(base + (1 if i < extra else 0)) * 10 for i in range(count)]


def timeline(pace, stop_step):
    """0-based steps to draw, and how long each stays. stop_step is 1-based and inclusive."""
    full = durations_for(STEPS, FULL_SECONDS)
    if pace == "gap":
        return list(range(STEPS)), durations_for(STEPS, GAP_SECONDS)
    if pace == "held":
        steps = list(range(stop_step))
        durations = full[:stop_step]
        durations[-1] = int(round(HOLD_SECONDS * 1000))
        return steps, durations
    return list(range(STEPS)), full


def alive_points(points):
    return points[np.isfinite(points[:, 0])]


def spread_and_median(points):
    """Radius holding 90% of the points, and their median. None when fewer than 5 remain."""
    good = alive_points(points)
    if len(good) < 5:
        return None, None, len(good)
    middle = np.median(good, axis=0)
    spread = float(np.percentile(np.linalg.norm(good - middle, axis=1), 90))
    return spread, middle, len(good)


def band_and_median(points):
    """Bridge length and height, 5th to 95th percentile, and the median."""
    good = alive_points(points)
    if len(good) < 5:
        return None, None, None, len(good)
    middle = np.median(good, axis=0)
    length = float(np.percentile(good[:, 0], 95) - np.percentile(good[:, 0], 5))
    height = float(np.percentile(good[:, 1], 95) - np.percentile(good[:, 1], 5))
    return length, height, middle, len(good)


def first_under(values, limit):
    """First 1-based step strictly under limit. None if it never happens."""
    for step, value in enumerate(values, start=1):
        if value is not None and value < limit:
            return step
    return None


def in_truck(point, center):
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    return bool(np.all(np.abs(point - center) <= half + 1e-6))


def in_bridge(point, center):
    """The scar on the deck: 30 m along the road, 4 m wide, 3 m tall from the deck top."""
    along = abs(point[0] - center[0]) <= BRIDGE[0] / 2 + 1e-6
    across = abs(point[2] - center[2]) <= BRIDGE[1] / 2 + 1e-6
    above = DECK_Y - 1e-6 <= point[1] <= DECK_Y + BRIDGE[2] + 1e-6
    return bool(along and across and above)


def where_text(point, center, on_target, deck=False):
    distance = float(np.linalg.norm(point - center))
    place = "inside" if on_target else "outside"
    if deck:
        height = point[1] - DECK_Y
        side = "above" if height >= 0 else "below"
        return f"{distance:.2f} m from where the fill began, {abs(height):.2f} m {side} the deck, {place}"
    return f"{distance:.2f} m from the truck centre, {place}"


def step_word(step):
    return "does not" if step is None else f"step {step}"


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, changes, clouds, measure, stop_step):
    kind = changes["kind"]
    parts, look = scenes(kind)
    eye, right, up, forward = camera(look, changes["distance"])
    shown, durations = timeline(changes["pace"], stop_step)
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    frames = []
    for step in shown:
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
        worlds = []
        for name, center, _size in parts:
            worlds.append(clouds[(name, tuple(center))][step])
        world = np.concatenate(worlds)
        if len(world):
            px, py, z = project(world, eye, right, up, forward)
            keep = (z > 0.4) & np.isfinite(world[:, 0])
            age = np.clip(np.full(int(keep.sum()), step) / max(STEPS - 1, 1), 0, 1)
            colors = heat(age)
            colors[:, 3] = 0.82
            depth = z[keep]
            diameter = (0.55 * (1.15 - 0.4 * age)) / depth * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            area = (diameter * 72 / 100) ** 2
            order = np.argsort(depth)[::-1]
            plot.scatter(px[keep][order], py[keep][order], s=area[order],
                         c=colors[order], linewidths=0, zorder=3)
        row = measure[step]
        bits = [f"step {step + 1}"]
        if kind in ("truck", "both"):
            bits.append(f"truck spread {row['spread']:.1f} m")
        if kind in ("bridge", "both"):
            bits.append(f"bridge {row['length']:.0f} m long, {row['height']:.1f} m high")
        sits = []
        if kind in ("truck", "both"):
            sits.append(where_text(row["truck_median"], row["truck_center"], row["truck_inside"]))
        if kind in ("bridge", "both"):
            sits.append(where_text(row["bridge_median"], row["bridge_center"], row["bridge_inside"], deck=True))
        caption = f"{number:02d}  {title}\n{'    '.join(bits)}\n{'    '.join(sits)}"
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_julia_dot_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    seconds = sum(durations) / 1000
    last = measure[shown[-1]]
    at = shown[-1] + 1
    print(f"julia-dot {number:02d}  {title:<28} {seconds:4.1f} s   {name.name}", flush=True)
    print(f"    truck spread under {UNDER_METRE:.0f} m at {step_word(last['under_metre'])}, "
          f"under {UNDER_DOT:.1f} m at {step_word(last['under_dot'])}", flush=True)
    print(f"    bridge length under {BRIDGE_SHORT:.0f} m at {step_word(last['under_length'])}", flush=True)
    if kind in ("truck", "both"):
        print(f"    step {at}: median {where_text(last['truck_median'], last['truck_center'], last['truck_inside'])}",
              flush=True)
    if kind in ("bridge", "both"):
        print(f"    step {at}: median {where_text(last['bridge_median'], last['bridge_center'], last['bridge_inside'], deck=True)}",
              flush=True)
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
center = np.array([C1, 0.0, 0.0])
rim = find_rim(center, direction)
c = center + DEPTH * rim * direction
starts = starting_ball()
place, life = orbits(starts, c)
body, axes, half = fit_start(starts)
still = int(np.sum(life == STEPS))

truck_center = np.array([0.0, TRUCK[2] / 2, 0.0])
bridge_center = np.array([0.0, DECK_Y + THICK / 2, 0.0])
truck_world, truck_scale = lay_truck(place, body, axes, half, truck_center)
bridge_world, bridge_scale = lay_bridge(place, body, axes, half, bridge_center)

spreads = []
lengths = []
measure = []
for step in range(STEPS):
    spread, truck_median, truck_count = spread_and_median(truck_world[step])
    length, height, bridge_median, bridge_count = band_and_median(bridge_world[step])
    spreads.append(spread)
    lengths.append(length)
    measure.append(dict(
        spread=spread, length=length, height=height,
        truck_median=truck_median, bridge_median=bridge_median,
        truck_count=truck_count, bridge_count=bridge_count,
        truck_center=truck_center, bridge_center=bridge_center,
        truck_inside=in_truck(truck_median, truck_center),
        bridge_inside=in_bridge(bridge_median, bridge_center),
    ))

under_metre = first_under(spreads, UNDER_METRE)
under_dot = first_under(spreads, UNDER_DOT)
under_length = first_under(lengths, BRIDGE_SHORT)
for row in measure:
    row["under_metre"] = under_metre
    row["under_dot"] = under_dot
    row["under_length"] = under_length

thin = [k for k in range(3) if half[k] < FLAT * half[0]]
OUTPUT.mkdir(exist_ok=True)
print("Julia set 01, the dot. The ball inside the rim, laid on a truck and on a bridge.", flush=True)
print(f"c1={C1}, depth={DEPTH}, rim={rim:.3f}, c=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})", flush=True)
print(f"start: ball radius {RADIUS} at 0. Half-widths {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}. "
      f"Thin axes: {'none' if not thin else thin}", flush=True)
print(f"Truck metres per unit {truck_scale[0]:.2f}, {truck_scale[1]:.2f}, {truck_scale[2]:.2f}. "
      f"Bridge metres per unit {bridge_scale[0]:.2f}, {bridge_scale[1]:.2f}, {bridge_scale[2]:.2f}.", flush=True)
print(f"Still at step {STEPS}: {still} of {POINTS}.", flush=True)
print(f"Truck spread {spreads[0]:.1f} m at step 1, {spreads[-1]:.1f} m at step {STEPS}. "
      f"Bridge {lengths[0]:.0f} m long at step 1, {lengths[-1]:.0f} m at step {STEPS}.", flush=True)
print(flush=True)
print(f"{'step':>4}  {'n':>3}  {'spread':>8}  {'length':>8}  {'height':>7}  truck median                  bridge median",
      flush=True)
for step, row in enumerate(measure, start=1):
    truck_line = where_text(row["truck_median"], row["truck_center"], row["truck_inside"])
    bridge_line = where_text(row["bridge_median"], row["bridge_center"], row["bridge_inside"], deck=True)
    print(f"{step:4d}  {row['truck_count']:3d}  {row['spread']:7.3f} m  {row['length']:6.2f} m  "
          f"{row['height']:6.2f} m  {truck_line}    {bridge_line}", flush=True)
print(flush=True)
print(f"Truck spread under {UNDER_METRE:.0f} m at {step_word(under_metre)}, "
      f"under {UNDER_DOT:.1f} m at {step_word(under_dot)}.", flush=True)
print(f"Bridge length under {BRIDGE_SHORT:.0f} m at {step_word(under_length)}.", flush=True)
print(flush=True)

# The both-picture uses its own centres. The offset from each centre matches the
# single pictures, so the median distances above are the ones printed per GIF.
both_truck = np.array([-26.0, TRUCK[2] / 2, 0.0])
both_bridge = np.array([12.0, DECK_Y + THICK / 2, 0.0])
clouds = {
    ("truck", tuple(truck_center)): truck_world,
    ("bridge", tuple(bridge_center)): bridge_world,
    ("truck", tuple(both_truck)): lay_truck(place, body, axes, half, both_truck)[0],
    ("bridge", tuple(both_bridge)): lay_bridge(place, body, axes, half, both_bridge)[0],
}
stop = under_dot if under_dot is not None else STEPS
for number, (title, changes) in enumerate(VARIANTS, start=1):
    render(number, title, changes, clouds, measure, stop)
print("\nSaved in", OUTPUT, flush=True)
