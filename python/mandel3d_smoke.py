"""3D Mandelbrot experiment: smoke that stays on a truck and on a bridge.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  with c fixed and the starts on a sheet

The constant is Julia set 01. c1 = 0, depth 0.60, the ball of starts that
shrinks to a dot. Every start in that set stays finite. The dot is the hit.
Smoke is the same set kept from settling: the birth cloud is a sheet, and
each frame REPLACE points are put back on that sheet.

The fit is the one from mandel3d_julia_truck.py. A thin axis keeps the long
axis's scale. On the truck the sheet stands up in the 6 x 2 x 2.5 m box.
On the bridge it lies on the deck, so the thin axis is the height and a
later wobble stays a low sheet rather than a tower.

The camera is the chase field, 60 degrees vertical, 14 degrees above the look
point, 640 x 360. Six animations, mandel3d_smoke_01.gif and so on.

1. Truck column from 15 m, the first 0.5 s.
2. The same column from 15 m, about 3 s.
3. The truck column from 40 m, about 3 s.
4. Bridge sheet from 40 m, the first 0.5 s.
5. The same sheet from 40 m, about 3 s.
6. Truck and bridge together from 40 m, about 3 s.

The script prints, for each picture, the points still drawn, how many are
replaced each frame, and at 0.5 s and at the last frame the truck and bridge
sizes and where the median sits.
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
DEPTH = 0.60               # 1 is the rim. Julia set 01, inside, where points stay finite
LONG = 0.70                # birth sheet, half-size along the rim direction
SHORT = 0.16               # half-size along x. The third axis is the thin one
POINTS = 180
REPLACE = 10               # points put back on the birth sheet each frame
SEED = 7
FAR = 8.0                  # past this length the orbit has flown off
INSIDE_ITER = 300
FLAT = 0.08                # an axis this small beside the long one is the thin axis
CHECK_STEPS = 200          # steps with no replacement, to see which points stay finite
AGE = 24                   # steps over which a point fades from white to grey

TRUCK = (6.0, 2.0, 2.5)            # length, width, height
BRIDGE = (30.0, 4.0, 3.0)          # length, width, height of the scar, on the deck
DECK_Y = 4.0
DECK_THICK = 0.45
THICK = 0.45               # metres. The bridge sheet is centred this far above the deck

DOT = 0.5                  # a cloud smaller than this is the dot of Julia set 01
SHEET = 1.0                # a bridge body taller than this is not a low sheet

FOV = 60.0                 # vertical field, degrees, the chase camera
ELEVATION = 14.0           # degrees above the look point
WIDTH, HEIGHT = 640, 360
GAP_SECONDS = 0.5          # the gap before the next shot
LONG_SECONDS = 3.0         # the long pictures
FRAME_MS = 50              # a GIF delay is a whole number of hundredths of a second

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
    ("truck column from 15 m, 0.5 s", dict(kind="truck", distance=15.0, seconds=GAP_SECONDS)),
    ("truck column from 15 m, 3 s", dict(kind="truck", distance=15.0, seconds=LONG_SECONDS)),
    ("truck column from 40 m, 3 s", dict(kind="truck", distance=40.0, seconds=LONG_SECONDS)),
    ("bridge sheet from 40 m, 0.5 s", dict(kind="bridge", distance=40.0, seconds=GAP_SECONDS)),
    ("bridge sheet from 40 m, 3 s", dict(kind="bridge", distance=40.0, seconds=LONG_SECONDS)),
    ("truck and bridge from 40 m, 3 s", dict(kind="both", distance=40.0, seconds=LONG_SECONDS)),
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


def birth(along, across, count, rng):
    """A new draw of the birth sheet: a disk, long along the rim, short along x."""
    angle = rng.random(count) * 2 * np.pi
    radius = np.sqrt(rng.random(count))
    return (radius * np.cos(angle) * LONG)[:, None] * along + (radius * np.sin(angle) * SHORT)[:, None] * across


def julia(points, c):
    """One step. A point past FAR becomes NaN and is not drawn."""
    a, b, z = points[:, 0], points[:, 1], points[:, 2]
    a2 = a * a - b * b - z * z + c[0]
    b2 = 2 * a * b - T * z * z + c[1]
    z2 = 2 * a * z + T * b * z + c[2]
    out = np.stack([a2, b2, z2], axis=1)
    bad = ~(np.isfinite(out).all(axis=1) & (np.sum(out * out, axis=1) < FAR * FAR))
    out[bad] = np.nan
    return out


def fit_start(starts):
    """Axes of the starting cloud. Later steps are measured in this frame."""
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


def lay_truck(local, scale, center):
    """The sheet standing up: length, height, width of the truck box."""
    return np.column_stack([
        center[0] + local[:, 0] * scale[0],
        center[1] + local[:, 1] * scale[1],
        center[2] + local[:, 2] * scale[2],
    ])


def lay_bridge(local, scale, center):
    """The sheet on the deck: length and width of the scar, height the thin axis."""
    return np.column_stack([
        center[0] + local[:, 0] * scale[0],
        center[1] + local[:, 2] * scale[2],
        center[2] + local[:, 1] * scale[1],
    ])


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


def frames_for(seconds):
    count = int(round(seconds * 1000 / FRAME_MS))
    return count, durations_for(count, seconds)


def frame_at(durations, seconds):
    """Frame on screen as the clock reaches seconds. Short pictures end on it."""
    acc = 0
    target = int(round(seconds * 1000))
    for i, ms in enumerate(durations):
        acc += ms
        if acc >= target:
            return i
    return len(durations) - 1


def span(values):
    """5th-to-95th percentile, the body of the cloud on one axis."""
    return float(np.percentile(values, 95) - np.percentile(values, 5))


def measure(truck, bridge, truck_center, bridge_center):
    """Sizes, and where the median sits. Truck and bridge are the points still drawn."""
    truck = truck[np.isfinite(truck[:, 0])]
    bridge = bridge[np.isfinite(bridge[:, 0])]
    tm = np.median(truck, axis=0)
    bm = np.median(bridge, axis=0)
    spread = float(np.percentile(np.linalg.norm(truck - tm, axis=1), 90))
    length, height, width = span(truck[:, 0]), span(truck[:, 1]), span(truck[:, 2])
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    inside = bool(np.all(np.abs(tm - truck_center) <= half + 1e-6))
    roof = truck_center[1] + TRUCK[2] / 2
    over_roof = float(tm[1] - roof)
    foot = abs(tm[0] - truck_center[0]) <= half[0] and abs(tm[2] - truck_center[2]) <= half[2]
    column = height > length and height > width and spread >= DOT and (inside or (foot and over_roof >= 0))
    bl, bh, bw = span(bridge[:, 0]), span(bridge[:, 1]), span(bridge[:, 2])
    along = float(bm[0] - bridge_center[0])
    across = float(bm[2] - bridge_center[2])
    above_deck = float(bm[1] - DECK_Y)
    above_began = float(bm[1] - bridge_center[1])
    on_span = np.abs(bridge[:, 0] - bridge_center[0]) <= BRIDGE[0] / 2
    on_width = np.abs(bridge[:, 2] - bridge_center[2]) <= BRIDGE[1] / 2
    on_height = (bridge[:, 1] >= DECK_Y) & (bridge[:, 1] <= DECK_Y + BRIDGE[2])
    scar = int(np.sum(on_span & on_width & on_height))
    low = bh < SHEET and above_deck > 0 and abs(along) <= BRIDGE[0] / 2
    return dict(
        n=len(truck), spread=spread, length=length, height=height, width=width,
        distance=float(np.linalg.norm(tm - truck_center)), inside=inside, over_roof=over_roof,
        column=column, bl=bl, bh=bh, bw=bw, along=along, across=across,
        above_deck=above_deck, above_began=above_began, scar=scar, low=low,
    )


def column_words(row):
    if row["spread"] < DOT:
        return "the dot"
    if row["column"]:
        return "still a column"
    return "not a column"


def sheet_words(row):
    if row["low"]:
        return "still a low sheet"
    return "not a low sheet"


def roof_words(row):
    gap = row["over_roof"]
    where = "inside" if row["inside"] else "outside"
    if gap >= 0:
        return f"{where}, {gap:.2f} m above the roof"
    return f"{where}, {-gap:.2f} m under the roof"


def report_row(tag, row):
    print(f"    {tag}: truck spread {row['spread']:.2f} m, "
          f"{row['length']:.2f} m long, {row['height']:.2f} m high, {row['width']:.2f} m wide",
          flush=True)
    print(f"        median {row['distance']:.2f} m from the truck centre, {roof_words(row)}. "
          f"{column_words(row)}", flush=True)
    began = "above" if row["above_began"] >= 0 else "below"
    print(f"        bridge {row['bl']:.1f} m long, {row['bh']:.2f} m high, {row['bw']:.1f} m wide, "
          f"{row['scar']} points in the scar", flush=True)
    print(f"        median {abs(row['above_began']):.2f} m {began} where the sheet began, "
          f"{abs(row['along']):.1f} m along the span, {row['above_deck']:.2f} m above the deck, "
          f"{row['across']:+.1f} m across. {sheet_words(row)}", flush=True)


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, changes, states, ages, measure_at):
    kind = changes["kind"]
    parts, look = scenes(kind)
    eye, right, up, forward = camera(look, changes["distance"])
    count, durations = frames_for(changes["seconds"])
    shown = list(range(count))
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
        world = states[(kind, step)]
        point_ages = ages[step]
        if kind == "both":
            point_ages = np.concatenate([point_ages, point_ages])
        good = np.isfinite(world[:, 0])
        if good.any():
            px, py, z = project(world[good], eye, right, up, forward)
            keep = z > 0.4
            shade = np.clip(point_ages[good][keep] / AGE, 0, 1)
            colors = heat(shade)
            colors[:, 3] = 0.82
            depth = z[keep]
            diameter = (0.55 * (1.15 - 0.4 * shade)) / depth * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            area = (diameter * 72 / 100) ** 2
            order = np.argsort(depth)[::-1]
            plot.scatter(px[keep][order], py[keep][order], s=area[order],
                         c=colors[order], linewidths=0, zorder=3)
        row = measure_at[step]
        bits = [f"{row['n']} points, {REPLACE} replaced"]
        if kind in ("truck", "both"):
            bits.append(f"truck {row['height']:.1f} m high, spread {row['spread']:.1f} m")
        if kind in ("bridge", "both"):
            bits.append(f"bridge {row['bl']:.0f} m long, {row['bh']:.1f} m high")
        read = []
        if kind in ("truck", "both"):
            read.append(column_words(row))
        if kind in ("bridge", "both"):
            read.append(sheet_words(row))
        caption = f"{number:02d}  {title}\n{'    '.join(bits)}\n{'    '.join(read)}"
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_smoke_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    seconds = sum(durations) / 1000
    at_gap = frame_at(durations, GAP_SECONDS)
    last = shown[-1]
    print(f"smoke {number:02d}  {title:<32} {seconds:4.2f} s   {row['n']} points, "
          f"{REPLACE} replaced each frame   {name.name}", flush=True)
    if at_gap == last:
        report_row("at 0.5 s, the last frame", measure_at[last])
    else:
        report_row("at 0.5 s", measure_at[at_gap])
        report_row(f"at the last frame, {seconds:.2f} s", measure_at[last])
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
x_axis = np.array([1.0, 0.0, 0.0])
center = np.array([C1, 0.0, 0.0])
rim = find_rim(center, direction)
c = center + DEPTH * rim * direction

starts = birth(direction, x_axis, POINTS, np.random.default_rng(SEED))
body, axes, half = fit_start(starts)
truck_scale = axis_scales(half, (TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2))
bridge_scale = axis_scales(half, (BRIDGE[0] / 2, BRIDGE[1] / 2, BRIDGE[2] / 2))
thin = [k for k in range(3) if half[k] < FLAT * half[0]]

held = starts.copy()
for _ in range(CHECK_STEPS):
    held = julia(held, c)
still = int(np.isfinite(held[:, 0]).sum())

long_count, _ = frames_for(LONG_SECONDS)
state = starts.copy()
ages = np.zeros(POINTS, dtype=int)
cloud = np.empty((long_count, POINTS, 3))
age_of = np.empty((long_count, POINTS), dtype=int)
replace_rng = np.random.default_rng(SEED + 99)
for frame in range(long_count):
    cloud[frame] = state
    age_of[frame] = ages
    state = julia(state, c)
    ages = ages + 1
    pick = replace_rng.choice(POINTS, size=REPLACE, replace=False)
    state[pick] = birth(direction, x_axis, REPLACE, replace_rng)
    ages[pick] = 0

truck_center = np.array([0.0, TRUCK[2] / 2, 0.0])
bridge_center = np.array([0.0, DECK_Y + THICK / 2, 0.0])
both_truck = np.array([-26.0, TRUCK[2] / 2, 0.0])
both_bridge = np.array([12.0, DECK_Y + THICK / 2, 0.0])

locals_ = (cloud - body) @ axes
measure_at = []
states = {}
for frame in range(long_count):
    local = locals_[frame]
    truck = lay_truck(local, truck_scale, truck_center)
    bridge = lay_bridge(local, bridge_scale, bridge_center)
    measure_at.append(measure(truck, bridge, truck_center, bridge_center))
    states[("truck", frame)] = truck
    states[("bridge", frame)] = bridge
    states[("both", frame)] = np.concatenate([
        lay_truck(local, truck_scale, both_truck),
        lay_bridge(local, bridge_scale, both_bridge),
    ])

OUTPUT.mkdir(exist_ok=True)
print("Smoke on the wreck. Julia set 01, a sheet of starts, points replaced each frame.", flush=True)
print(f"c1={C1}, depth={DEPTH}, rim={rim:.3f}, c=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})", flush=True)
print(f"Birth sheet {LONG:.2f} along the rim, {SHORT:.2f} along x. "
      f"Half-widths {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}. "
      f"Thin axes: {'none' if not thin else thin}", flush=True)
print(f"Truck metres per unit {truck_scale[0]:.2f}, {truck_scale[1]:.2f}, {truck_scale[2]:.2f}. "
      f"Bridge metres per unit {bridge_scale[0]:.2f}, {bridge_scale[1]:.2f}, {bridge_scale[2]:.2f}.", flush=True)
print(f"With no replacement, still finite after {CHECK_STEPS} steps: {still} of {POINTS}.", flush=True)
print(f"Replace {REPLACE} points each frame.", flush=True)
print(flush=True)
for number, (title, changes) in enumerate(VARIANTS, start=1):
    render(number, title, changes, states, age_of, measure_at)
print("\nSaved in", OUTPUT, flush=True)
