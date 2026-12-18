"""3D Mandelbrot experiment: twelve trials at a larger smoke.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c

The smoke already measured is one puff of Julia set 01: a sheet of starts,
10 points put back on that sheet each frame. It stays a column about 1.5 m
high on the truck and a low sheet about 3.5 m long on the bridge. These
twelve pictures try to make that body larger, and they are smoke only.

A trial is one of four changes.

  More points put back on the one sheet. The birth sheet is 6 m by 2.5 m
  on the truck and 30 m by 4 m on the bridge, so a higher count keeps more
  of that sheet in the picture.

  The same sheet at depth 0.80, still inside the rim, still 10 replaced.
  The puff settles farther from where it was born.

  Several puffs, each with its own 180 points and its own 10 replacements.
  On the truck they are stacked. On the bridge they are seated along the
  scar. The seat is fixed: it is the shift that puts that puff's settled
  median on its station and on the centre line of the deck. Truck puffs
  and bridge puffs are placed apart, because the axis that lifts the truck
  is the axis that carries a bridge sheet sideways off the deck.

  The same eight bridge puffs drawn as larger translucent marks, and again
  as a mesh. A face is drawn only when all three edges are shorter than
  MESH_EDGE, so the mesh can join a puff to its neighbour and cannot sail
  across a gap.

The fit is the one from mandel3d_julia_truck.py. A thin axis keeps the long
axis's scale. The camera is the chase field, 60 degrees vertical, 14 degrees
above the look point, 640 x 360. Each picture is 3.00 s, sixty frames of
50 ms. The script prints the body at 0.5 s and at 3 s.

Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import tri as mtri
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"

T = 0.3
C1 = 0.0
ANGLE = 0.6
DEPTH = 0.60               # Julia set 01, the long-life set
DEEP = 0.80                # still inside the rim, a larger settled puff
LONG = 0.70
SHORT = 0.16
POINTS = 180
REPLACE = 10
HEAVY = 24                 # more births, so more of the sheet stays in the body
FULL = 48
SEED = 7
SEEDS = (7, 11, 13, 17, 19, 23, 29, 31)   # one seed per puff, so copies are not stamps
FAR = 8.0
INSIDE_ITER = 300
FLAT = 0.08
CHECK_STEPS = 200
AGE = 24

TRUCK = (6.0, 2.0, 2.5)
BRIDGE = (30.0, 4.0, 3.0)
DECK_Y = 4.0
DECK_THICK = 0.45
THICK = 0.45

DOT = 0.5
SHEET = 1.0
MARK = 0.55                # droplet diameter, metres, the measured smoke
SOFT_MARK = 1.6            # a larger translucent mark, same points
SOFT_ALPHA = 0.28
MESH_EDGE = 2.0            # a face longer than this is not drawn
MESH_ALPHA = 0.22
STACK_NEAR = 1.0           # metres between stacked puff centres
STACK_FAR = 2.2
ROW_WIDE = 6.0             # metres between bridge stations
ROW_CLOSE = 3.6

FOV = 60.0
ELEVATION = 14.0
WIDTH, HEIGHT = 640, 360
LONG_SECONDS = 3.0
GAP_SECONDS = 0.5
FRAME_MS = 50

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
        low, high = (middle, high) if is_inside(center + middle * direction) else (low, middle)
    return low


def birth(along, across, count, rng):
    angle = rng.random(count) * 2 * np.pi
    radius = np.sqrt(rng.random(count))
    return (radius * np.cos(angle) * LONG)[:, None] * along + (radius * np.sin(angle) * SHORT)[:, None] * across


def julia(points, c):
    a, b, z = points[:, 0], points[:, 1], points[:, 2]
    out = np.stack([
        a * a - b * b - z * z + c[0],
        2 * a * b - T * z * z + c[1],
        2 * a * z + T * b * z + c[2],
    ], axis=1)
    bad = ~(np.isfinite(out).all(axis=1) & (np.sum(out * out, axis=1) < FAR * FAR))
    out[bad] = np.nan
    return out


def fit_start(starts):
    body = np.median(starts, axis=0)
    sample = starts - body
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    half = np.percentile(np.abs(sample @ axes), 90, axis=0)
    return body, axes, np.maximum(half, 1e-4)


def axis_scales(half, fills):
    long_scale = fills[0] / half[0]
    scale = np.empty(3)
    for k in range(3):
        scale[k] = long_scale if half[k] < FLAT * half[0] else fills[k] / half[k]
    return scale


def lay_truck(local, scale, center):
    return np.column_stack([
        center[0] + local[:, 0] * scale[0],
        center[1] + local[:, 1] * scale[1],
        center[2] + local[:, 2] * scale[2],
    ])


def lay_bridge(local, scale, center):
    return np.column_stack([
        center[0] + local[:, 0] * scale[0],
        center[1] + local[:, 2] * scale[2],
        center[2] + local[:, 1] * scale[1],
    ])


def scenes(kind):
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
    total = int(round(seconds * 1000))
    total -= total % 10
    tenths = total // 10
    base, extra = divmod(tenths, count)
    return [(base + (1 if i < extra else 0)) * 10 for i in range(count)]


def frames_for(seconds):
    count = int(round(seconds * 1000 / FRAME_MS))
    return count, durations_for(count, seconds)


def frame_at(durations, seconds):
    acc = 0
    target = int(round(seconds * 1000))
    for i, ms in enumerate(durations):
        acc += ms
        if acc >= target:
            return i
    return len(durations) - 1


def span(values):
    return float(np.percentile(values, 95) - np.percentile(values, 5))


def finite(points):
    return points[np.isfinite(points[:, 0])]


def measure_truck(points, center):
    points = finite(points)
    med = np.median(points, axis=0)
    spread = float(np.percentile(np.linalg.norm(points - med, axis=1), 90))
    length, height, width = span(points[:, 0]), span(points[:, 1]), span(points[:, 2])
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    inside = bool(np.all(np.abs(med - center) <= half + 1e-6))
    roof = center[1] + TRUCK[2] / 2
    over_roof = float(med[1] - roof)
    foot = abs(med[0] - center[0]) <= half[0] and abs(med[2] - center[2]) <= half[2]
    column = height > length and height > width and spread >= DOT and (inside or (foot and over_roof >= 0))
    return dict(
        n=len(points), spread=spread, length=length, height=height, width=width,
        distance=float(np.linalg.norm(med - center)), inside=inside, over_roof=over_roof,
        foot=foot, dx=float(med[0] - center[0]), dz=float(med[2] - center[2]), column=column,
    )


def measure_bridge(points, center):
    points = finite(points)
    med = np.median(points, axis=0)
    length, height, width = span(points[:, 0]), span(points[:, 1]), span(points[:, 2])
    along = float(med[0] - center[0])
    across = float(med[2] - center[2])
    above_deck = float(med[1] - DECK_Y)
    above_began = float(med[1] - center[1])
    on_span = np.abs(points[:, 0] - center[0]) <= BRIDGE[0] / 2
    on_width = np.abs(points[:, 2] - center[2]) <= BRIDGE[1] / 2
    on_height = (points[:, 1] >= DECK_Y) & (points[:, 1] <= DECK_Y + BRIDGE[2])
    scar = int(np.sum(on_span & on_width & on_height))
    # Across the deck as well as along it. A median past the side is not on the wreck.
    low = (height < SHEET and above_deck > 0 and abs(along) <= BRIDGE[0] / 2
           and abs(across) <= BRIDGE[1] / 2)
    return dict(
        n=len(points), bl=length, bh=height, bw=width, along=along, across=across,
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
    if abs(row["across"]) > BRIDGE[1] / 2:
        return "off the side of the deck"
    return "not a low sheet"


def roof_words(row):
    where = "inside" if row["inside"] else "outside"
    gap = row["over_roof"]
    if gap >= 0:
        return f"{where}, {gap:.2f} m above the roof"
    return f"{where}, {-gap:.2f} m under the roof"


def report_truck(row):
    foot = "over the truck" if row["foot"] else "off the truck"
    print(f"        truck spread {row['spread']:.2f} m, "
          f"{row['length']:.2f} m long, {row['height']:.2f} m high, {row['width']:.2f} m wide",
          flush=True)
    print(f"        median {row['distance']:.2f} m from the centre, {roof_words(row)}, "
          f"{row['dx']:+.2f} m along, {row['dz']:+.2f} m across, footprint {foot}. "
          f"{column_words(row)}", flush=True)


def report_bridge(row):
    began = "above" if row["above_began"] >= 0 else "below"
    print(f"        bridge {row['bl']:.1f} m long, {row['bh']:.2f} m high, {row['bw']:.1f} m wide, "
          f"{row['scar']} of {row['n']} points in the scar", flush=True)
    print(f"        median {abs(row['above_began']):.2f} m {began} where the sheet began, "
          f"{abs(row['along']):.1f} m along the span, {row['above_deck']:.2f} m above the deck, "
          f"{row['across']:+.1f} m across. {sheet_words(row)}", flush=True)


def evolve(c, replace, seed, count, along, across):
    """One puff. Returns local coordinates and ages, one row per frame."""
    state = birth(along, across, POINTS, np.random.default_rng(seed))
    ages = np.zeros(POINTS, dtype=int)
    rng = np.random.default_rng(seed + 99)
    local = np.empty((count, POINTS, 3))
    age_of = np.empty((count, POINTS), dtype=int)
    for frame in range(count):
        local[frame] = (state - body) @ axes
        age_of[frame] = ages
        state = julia(state, c)
        ages = ages + 1
        pick = rng.choice(POINTS, size=replace, replace=False)
        state[pick] = birth(along, across, replace, rng)
        ages[pick] = 0
    return local, age_of


def still_finite(c, seed, along, across):
    held = birth(along, across, POINTS, np.random.default_rng(seed))
    for _ in range(CHECK_STEPS):
        held = julia(held, c)
    return int(np.isfinite(held[:, 0]).sum())


def stack_frames(puffs, offsets, center):
    frames = []
    ages = []
    for frame in range(puffs[0][0].shape[0]):
        pts, ag = [], []
        for (local, age), dy in zip(puffs, offsets):
            pts.append(lay_truck(local[frame], truck_scale, center + np.array([0.0, dy, 0.0])))
            ag.append(age[frame])
        frames.append(np.concatenate(pts))
        ages.append(np.concatenate(ag))
    return frames, ages


def seats_for(puffs, stations, center):
    """A fixed shift per puff, from its own settled median onto the station."""
    origins = []
    for local, _age in puffs:
        pooled = np.concatenate([lay_bridge(local[frame], bridge_scale, center) for frame in range(30, 60)])
        med = np.median(finite(pooled), axis=0)
        origins.append(center + np.array([
            stations[len(origins)] - (med[0] - center[0]),
            0.0,
            -(med[2] - center[2]),
        ]))
    return origins


def row_frames(puffs, origins):
    frames = []
    ages = []
    for frame in range(puffs[0][0].shape[0]):
        pts, ag = [], []
        for (local, age), origin in zip(puffs, origins):
            pts.append(lay_bridge(local[frame], bridge_scale, origin))
            ag.append(age[frame])
        frames.append(np.concatenate(pts))
        ages.append(np.concatenate(ag))
    return frames, ages


def draw_points(plot, points, ages, eye, right, up, forward, mark, alpha):
    good = np.isfinite(points[:, 0])
    if not good.any():
        return
    px, py, z = project(points[good], eye, right, up, forward)
    keep = z > 0.4
    shade = np.clip(ages[good][keep] / AGE, 0, 1)
    colors = heat(shade)
    colors[:, 3] = alpha
    depth = z[keep]
    diameter = (mark * (1.15 - 0.4 * shade)) / depth * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
    area = (diameter * 72 / 100) ** 2
    order = np.argsort(depth)[::-1]
    plot.scatter(px[keep][order], py[keep][order], s=area[order], c=colors[order], linewidths=0, zorder=3)


def draw_mesh(plot, points, ages, eye, right, up, forward):
    good = np.isfinite(points[:, 0])
    pts = points[good]
    ag = ages[good]
    if len(pts) < 8:
        return
    try:
        faces = mtri.Triangulation(pts[:, 0], pts[:, 2]).triangles
    except RuntimeError:
        return
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    short = ((np.linalg.norm(a - b, axis=1) < MESH_EDGE)
             & (np.linalg.norm(b - c, axis=1) < MESH_EDGE)
             & (np.linalg.norm(c - a, axis=1) < MESH_EDGE))
    faces = faces[short]
    if len(faces) == 0:
        return
    px, py, z = project(pts, eye, right, up, forward)
    front = np.all(z[faces] > 0.4, axis=1)
    faces = faces[front]
    if len(faces) == 0:
        return
    verts = np.stack([px[faces], py[faces]], axis=2)
    shade = np.clip(ag[faces].mean(axis=1) / AGE, 0, 1)
    colors = heat(shade)
    colors[:, 3] = MESH_ALPHA
    order = np.argsort(z[faces].mean(axis=1))[::-1]
    plot.add_collection(PolyCollection(verts[order], facecolors=colors[order], edgecolors="none", zorder=2))


def render(number, title, kind, distance, worlds, ages, rows, replaced, mode):
    parts, look = scenes(kind)
    eye, right, up, forward = camera(look, distance)
    count, durations = frames_for(LONG_SECONDS)
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    frames = []
    for step in range(count):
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
        if mode == "mesh":
            draw_mesh(plot, worlds[step], ages[step], eye, right, up, forward)
            draw_points(plot, worlds[step], ages[step], eye, right, up, forward, MARK * 0.7, 0.75)
        elif mode == "soft":
            draw_points(plot, worlds[step], ages[step], eye, right, up, forward, SOFT_MARK, SOFT_ALPHA)
        else:
            draw_points(plot, worlds[step], ages[step], eye, right, up, forward, MARK, 0.82)
        row = rows[step]
        bits = [f"{row.get('shown', row['n'])} points, {replaced}"]
        read = []
        if kind in ("truck", "both") and "height" in row:
            bits.append(f"truck {row['height']:.1f} m high")
            read.append(column_words(row))
        if kind in ("bridge", "both") and "bl" in row:
            bits.append(f"bridge {row['bl']:.0f} m long, {row['bh']:.1f} m high")
            read.append(sheet_words(row))
        caption = f"{number:02d}  {title}\n{'    '.join(bits)}\n{'    '.join(read)}"
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_smoke_body_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    seconds = sum(durations) / 1000
    at_gap = frame_at(durations, GAP_SECONDS)
    print(f"body {number:02d}  {title:<36} {seconds:4.2f} s   {replaced}   {name.name}", flush=True)
    for tag, index in (("at 0.5 s", at_gap), (f"at the last frame, {seconds:.2f} s", count - 1)):
        print(f"    {tag}:", flush=True)
        row = rows[index]
        if "height" in row:
            report_truck(row)
        if "bl" in row:
            report_bridge(row)
    if "column" in rows[0]:
        held = sum(1 for row in rows[at_gap:] if row["column"])
        print(f"        column on {held} of the {count - at_gap} frames from 0.5 s on", flush=True)
    if "low" in rows[0]:
        held = sum(1 for row in rows[at_gap:] if row["low"])
        print(f"        low sheet on {held} of the {count - at_gap} frames from 0.5 s on", flush=True)
    return name


def one_cloud(local, age, kind):
    """Lay one puff on the truck and on the bridge, and keep the laying the picture shows."""
    truck_c = np.array([0.0, TRUCK[2] / 2, 0.0])
    bridge_c = np.array([0.0, DECK_Y + THICK / 2, 0.0])
    worlds, ages, rows = [], [], []
    for frame in range(local.shape[0]):
        truck = lay_truck(local[frame], truck_scale, truck_c)
        bridge = lay_bridge(local[frame], bridge_scale, bridge_c)
        row = measure_truck(truck, truck_c)
        row.update(measure_bridge(bridge, bridge_c))
        row["n"] = row["n"] if kind == "truck" else measure_bridge(bridge, bridge_c)["n"]
        worlds.append(truck if kind == "truck" else bridge)
        ages.append(age[frame])
        rows.append(row)
    return worlds, ages, rows


def placed_rows(worlds, kind, center):
    rows = []
    for points in worlds:
        if kind == "truck":
            rows.append(measure_truck(points, center))
        else:
            rows.append(measure_bridge(points, center))
    return rows


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
x_axis = np.array([1.0, 0.0, 0.0])
origin = np.array([C1, 0.0, 0.0])
rim = find_rim(origin, direction)
c_set = origin + DEPTH * rim * direction
c_deep = origin + DEEP * rim * direction

starts = birth(direction, x_axis, POINTS, np.random.default_rng(SEED))
body, axes, half = fit_start(starts)
truck_scale = axis_scales(half, (TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2))
bridge_scale = axis_scales(half, (BRIDGE[0] / 2, BRIDGE[1] / 2, BRIDGE[2] / 2))

heat = LinearSegmentedColormap.from_list("dry", PALETTE)
frame_count, _durations = frames_for(LONG_SECONDS)

puff = evolve(c_set, REPLACE, SEED, frame_count, direction, x_axis)
heavy = evolve(c_set, HEAVY, SEED, frame_count, direction, x_axis)
full = evolve(c_set, FULL, SEED, frame_count, direction, x_axis)
deep = evolve(c_deep, REPLACE, SEED, frame_count, direction, x_axis)
copies = [evolve(c_set, REPLACE, seed, frame_count, direction, x_axis) for seed in SEEDS]

truck_center = np.array([0.0, TRUCK[2] / 2, 0.0])
bridge_center = np.array([0.0, DECK_Y + THICK / 2, 0.0])
near_off = (np.arange(3) - 1.0) * STACK_NEAR
far_off = (np.arange(3) - 1.0) * STACK_FAR
wide_stations = (np.arange(5) - 2.0) * ROW_WIDE
close_stations = (np.arange(8) - 3.5) * ROW_CLOSE
near_world, near_age = stack_frames(copies[:3], near_off, truck_center)
far_world, far_age = stack_frames(copies[:3], far_off, truck_center)
wide_seat = seats_for(copies[:5], wide_stations, bridge_center)
close_seat = seats_for(copies[:8], close_stations, bridge_center)
wide_world, wide_age = row_frames(copies[:5], wide_seat)
close_world, close_age = row_frames(copies[:8], close_seat)

both_truck = np.array([-26.0, TRUCK[2] / 2, 0.0])
both_bridge = np.array([12.0, DECK_Y + THICK / 2, 0.0])
both_stack, both_stack_age = stack_frames(copies[:3], near_off, both_truck)
both_seat = seats_for(copies[:8], close_stations, both_bridge)
both_row, both_row_age = row_frames(copies[:8], both_seat)
both_world = [np.concatenate([tw, bw]) for tw, bw in zip(both_stack, both_row)]
both_age = [np.concatenate([ta, ba]) for ta, ba in zip(both_stack_age, both_row_age)]
both_rows = []
for tw, bw in zip(both_stack, both_row):
    row = measure_truck(tw, both_truck)
    truck_n = row["n"]
    row.update(measure_bridge(bw, both_bridge))
    row["shown"] = truck_n + row["n"]
    both_rows.append(row)

OUTPUT.mkdir(exist_ok=True)
print("Twelve trials at a larger smoke. Julia set 01, smoke only.", flush=True)
print(f"rim={rim:.3f}. depth {DEPTH}: c=({c_set[0]:.3f}, {c_set[1]:.3f}, {c_set[2]:.3f}). "
      f"depth {DEEP}: c=({c_deep[0]:.3f}, {c_deep[1]:.3f}, {c_deep[2]:.3f}).", flush=True)
print(f"Half-widths {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}. "
      f"Truck m/unit {truck_scale[0]:.2f}, {truck_scale[1]:.2f}, {truck_scale[2]:.2f}. "
      f"Bridge m/unit {bridge_scale[0]:.2f}, {bridge_scale[1]:.2f}, {bridge_scale[2]:.2f}.", flush=True)
print(f"No replacement, {CHECK_STEPS} steps: depth {DEPTH} keeps "
      f"{still_finite(c_set, SEED, direction, x_axis)} of {POINTS}, "
      f"depth {DEEP} keeps {still_finite(c_deep, SEED, direction, x_axis)} of {POINTS}.", flush=True)
print("Bridge seats, settled median onto the station, along then across, metres:", flush=True)
for station, seat in zip(close_stations, close_seat):
    print(f"    station {station:+5.1f}   seat {seat[0] - bridge_center[0]:+5.1f} along, "
          f"{seat[2] - bridge_center[2]:+4.1f} across", flush=True)
print(flush=True)

jobs = []

worlds, ages, rows = one_cloud(*heavy, "truck")
jobs.append(("24 replaced, one puff, truck", "truck", 15.0, worlds, ages, rows, "24 each frame", "dots"))

worlds, ages, rows = one_cloud(*heavy, "bridge")
jobs.append(("24 replaced, one puff, bridge", "bridge", 40.0, worlds, ages, rows, "24 each frame", "dots"))

worlds, ages, rows = one_cloud(*full, "bridge")
jobs.append(("48 replaced, one puff, bridge", "bridge", 40.0, worlds, ages, rows, "48 each frame", "dots"))

worlds, ages, rows = one_cloud(*deep, "truck")
jobs.append(("depth 0.80, one puff, truck", "truck", 15.0, worlds, ages, rows, "10 each frame", "dots"))

worlds, ages, rows = one_cloud(*deep, "bridge")
jobs.append(("depth 0.80, one puff, bridge", "bridge", 40.0, worlds, ages, rows, "10 each frame", "dots"))

rows = placed_rows(near_world, "truck", truck_center)
jobs.append(("three puffs, 1.0 m apart", "truck", 15.0, near_world, near_age, rows, "10 in each of 3 puffs", "dots"))

rows = placed_rows(far_world, "truck", truck_center)
jobs.append(("three puffs, 2.2 m apart", "truck", 15.0, far_world, far_age, rows, "10 in each of 3 puffs", "dots"))

rows = placed_rows(wide_world, "bridge", bridge_center)
jobs.append(("five puffs, 6 m apart", "bridge", 40.0, wide_world, wide_age, rows, "10 in each of 5 puffs", "dots"))

rows = placed_rows(close_world, "bridge", bridge_center)
jobs.append(("eight puffs, 3.6 m apart", "bridge", 40.0, close_world, close_age, rows, "10 in each of 8 puffs", "dots"))

rows = placed_rows(close_world, "bridge", bridge_center)
jobs.append(("eight puffs, soft marks", "bridge", 40.0, close_world, close_age, rows, "10 in each of 8 puffs", "soft"))

rows = placed_rows(close_world, "bridge", bridge_center)
jobs.append(("eight puffs, a short mesh", "bridge", 40.0, close_world, close_age, rows, "10 in each of 8 puffs", "mesh"))

jobs.append(("three puffs and eight puffs", "both", 40.0, both_world, both_age, both_rows, "10 in each puff", "dots"))

for number, job in enumerate(jobs, start=1):
    render(number, *job)
print("\nSaved in", OUTPUT, flush=True)
