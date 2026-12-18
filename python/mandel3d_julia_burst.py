"""3D Mandelbrot experiment: bring Julia set 04 down onto the deck.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  with c fixed and the start a ball at 0

This is the set from mandel3d_julia_04. c1 = -0.125, depth 0.99, a ball of
radius 0.50 centred at 0. Half the points are gone at step 14, and the bridge
body there is 26 m long and 8.4 m high, with the middle below the deck. The
fit of the start is the one from mandel3d_julia_truck.py. A thin axis keeps
the long axis's scale. On the truck the sheet stands up in the 6 x 2 x 2.5 m
box. On the bridge it lies across the scar.

The raw pictures leave that fit alone. The seated pictures keep the length,
and bring the height down with one scale for the whole life: the tallest
step's 5th-to-95th height fills the 3 m scar, and each step's 5th percentile
stands on the deck. The deck pictures do the same for the width, so the widest
step fills the 4 m deck and each step is centred on it. The box picture seats
the truck into the truck the same way, on all three axes.

Six animations, mandel3d_julia_burst_01.gif and so on. The camera is the chase
field, 60 degrees vertical, 14 degrees above the look point, 640 x 360.

1. Bridge from 40 m, raw, the full life, 1.5 s.
2. Truck from 15 m, raw.
3. Bridge from 40 m, height brought down, width left raw.
4. Bridge from 40 m, height and width brought onto the deck.
5. Truck and bridge from 40 m, truck seated in its box, bridge on the deck.
6. The deck bridge, played to the half-gone step, then that frame held 0.5 s.

The script prints, for each picture, the half-gone step, and the length,
height and width of what remains, and where the median sits.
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
C1 = -0.125
ANGLE = 0.6                 # direction from the axis to the rim, in radians
DEPTH = 0.99                # 1 is the rim. Julia set 04, near the rim
RADIUS = 0.50
POINTS = 180
SEED = 4                    # variant 04 in mandel3d_julia_truck.py
FAR = 8.0                  # past this length the orbit has flown off
STEPS = 18
INSIDE_ITER = 300
FLAT = 0.08                # an axis this small beside the long one is the thin axis
THICK = 0.45               # metres. The raw bridge sheet is centred this far above the deck

TRUCK = (6.0, 2.0, 2.5)            # length, width, height
BRIDGE = (30.0, 4.0, 3.0)          # length, width, height of the scar, on the deck
DECK_Y = 4.0
DECK_THICK = 0.45

FOV = 60.0                  # vertical field, degrees, the chase camera
ELEVATION = 14.0            # degrees above the look point
WIDTH, HEIGHT = 640, 360
FULL_SECONDS = 1.5
HOLD_SECONDS = 0.5          # picture 6 holds the half-gone frame this long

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
    ("bridge from 40 m, raw", dict(kind="bridge", distance=40.0, seat="raw", pace="full")),
    ("truck from 15 m, raw", dict(kind="truck", distance=15.0, seat="raw", pace="full")),
    ("bridge from 40 m, height down", dict(kind="bridge", distance=40.0, seat="height", pace="full")),
    ("bridge from 40 m, on the deck", dict(kind="bridge", distance=40.0, seat="deck", pace="full")),
    ("truck and bridge, seated", dict(kind="both", distance=40.0, seat="box", pace="full")),
    ("bridge on the deck, held", dict(kind="bridge", distance=40.0, seat="deck", pace="held")),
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
    """The ball of Julia set 04. Same draw as variant 04 of mandel3d_julia_truck.py."""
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


def alive_mask(world, life, step):
    return (life > step) & np.isfinite(world[step, :, 0])


def column_span(values):
    """5th-to-95th percentile, the body of the cloud on one axis."""
    return float(np.percentile(values, 95) - np.percentile(values, 5))


def max_span(world, life, axis):
    spans = []
    for step in range(STEPS):
        values = world[step, alive_mask(world, life, step), axis]
        if len(values) >= 5:
            spans.append(column_span(values))
    return max(spans) if spans else 1.0


def seat_from_floor(world, life, axis, floor, limit):
    """One scale for the whole life. Each step's 5th percentile stands on floor.

    The tallest step's body fills `limit` metres. A shorter step stays shorter,
    so a rise stays a rise.
    """
    out = world.copy()
    scale = limit / max(max_span(world, life, axis), 1e-6)
    for step in range(STEPS):
        mask = alive_mask(world, life, step)
        values = world[step, mask, axis]
        if len(values) < 5:
            continue
        low = float(np.percentile(values, 5))
        out[step, mask, axis] = floor + (values - low) * scale
    return out, scale


def seat_centred(world, life, axis, centre, limit):
    """One scale for the whole life. Each step's body is centred on centre.

    The widest step's body fills `limit` metres.
    """
    out = world.copy()
    scale = limit / max(max_span(world, life, axis), 1e-6)
    for step in range(STEPS):
        mask = alive_mask(world, life, step)
        values = world[step, mask, axis]
        if len(values) < 5:
            continue
        low = float(np.percentile(values, 5))
        high = float(np.percentile(values, 95))
        mid = (low + high) / 2
        out[step, mask, axis] = centre + (values - mid) * scale
    return out, scale


def seat_worlds(truck, bridge, life, mode, truck_x):
    """raw leaves the fit. height brings the bridge height down. deck also
    brings the width onto the deck. box does that and seats the truck in its box.
    """
    truck = truck.copy()
    bridge = bridge.copy()
    scales = {}
    if mode in ("height", "deck", "box"):
        bridge, scales["bridge_height"] = seat_from_floor(bridge, life, 1, DECK_Y, BRIDGE[2])
    if mode in ("deck", "box"):
        bridge, scales["bridge_width"] = seat_centred(bridge, life, 2, 0.0, BRIDGE[1])
    if mode == "box":
        truck, scales["truck_length"] = seat_centred(truck, life, 0, truck_x, TRUCK[0])
        truck, scales["truck_height"] = seat_from_floor(truck, life, 1, 0.0, TRUCK[2])
        truck, scales["truck_width"] = seat_centred(truck, life, 2, 0.0, TRUCK[1])
    return truck, bridge, scales


def world_key(center):
    return tuple(np.round(np.asarray(center, dtype=float), 5))


def half_gone(life):
    """First 1-based step at which half the points have flown off."""
    for step in range(STEPS + 1):
        if np.sum(life <= step) >= len(life) / 2:
            return step + 1
    return None


def body_at(world, life, step):
    mask = alive_mask(world, life, step)
    return world[step, mask]


def truck_stats(points, center):
    if len(points) < 5:
        return None
    middle = np.median(points, axis=0)
    spread = float(np.percentile(np.linalg.norm(points - middle, axis=1), 90))
    height = column_span(points[:, 1])
    length = column_span(points[:, 0])
    width = column_span(points[:, 2])
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    inside = int(np.sum(np.all(np.abs(points - center) <= half + 1e-6, axis=1)))
    return dict(n=len(points), spread=spread, height=height, length=length, width=width,
                median=middle, inside=inside, center=center)


def bridge_stats(points, center):
    if len(points) < 5:
        return None
    middle = np.median(points, axis=0)
    length = column_span(points[:, 0])
    height = column_span(points[:, 1])
    width = column_span(points[:, 2])
    below = int(np.sum(points[:, 1] < DECK_Y - 1e-6))
    above = int(np.sum(points[:, 1] > DECK_Y + BRIDGE[2] + 1e-6))
    on_span = np.abs(points[:, 0] - center[0]) <= BRIDGE[0] / 2 + 1e-6
    on_width = np.abs(points[:, 2] - center[2]) <= BRIDGE[1] / 2 + 1e-6
    on_height = (points[:, 1] >= DECK_Y - 1e-6) & (points[:, 1] <= DECK_Y + BRIDGE[2] + 1e-6)
    inside = int(np.sum(on_span & on_width & on_height))
    return dict(n=len(points), length=length, height=height, width=width,
                median=middle, below=below, above=above, inside=inside, center=center)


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
    if pace == "held":
        steps = list(range(stop_step))
        durations = full[:stop_step]
        durations[-1] = int(round(HOLD_SECONDS * 1000))
        return steps, durations
    return list(range(STEPS)), full


def bridge_line(stats):
    if stats is None:
        return "bridge —"
    median = stats["median"]
    centre = stats["center"]
    height = median[1] - DECK_Y
    side = "above" if height >= 0 else "below"
    along = median[0] - centre[0]
    across = median[2] - centre[2]
    return (f"bridge {stats['length']:.1f} m long, {stats['height']:.1f} m high, {stats['width']:.1f} m wide, "
            f"{stats['inside']} of {stats['n']} in the scar, "
            f"median {abs(height):.2f} m {side} the deck, {along:+.1f} m along, {across:+.1f} m across, "
            f"{stats['below']} below, {stats['above']} above")


def truck_line(stats):
    if stats is None:
        return "truck —"
    offset = stats["median"] - stats["center"]
    distance = float(np.linalg.norm(offset))
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    place = "inside" if np.all(np.abs(offset) <= half + 1e-6) else "outside"
    return (f"truck spread {stats['spread']:.1f} m, {stats['length']:.1f} m long, "
            f"{stats['height']:.1f} m high, {stats['width']:.1f} m wide, "
            f"{stats['inside']} of {stats['n']} in the box, "
            f"median {distance:.2f} m from the centre, {place}")


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, changes, worlds, life, half_step):
    kind = changes["kind"]
    parts, look = scenes(kind)
    eye, right, up, forward = camera(look, changes["distance"])
    shown, durations = timeline(changes["pace"], half_step)
    seat = changes["seat"]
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
        drawn = []
        for name, center, _size in parts:
            drawn.append(worlds[(seat, name, world_key(center))][step])
        world = np.concatenate(drawn)
        finite = np.isfinite(world[:, 0])
        if np.any(finite):
            px, py, z = project(world, eye, right, up, forward)
            keep = finite & (z > 0.4)
            age = np.clip(np.full(int(keep.sum()), step) / max(STEPS - 1, 1), 0, 1)
            colors = heat(age)
            colors[:, 3] = 0.82
            depth = z[keep]
            diameter = (0.55 * (1.15 - 0.4 * age)) / depth * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
            area = (diameter * 72 / 100) ** 2
            order = np.argsort(depth)[::-1]
            plot.scatter(px[keep][order], py[keep][order], s=area[order],
                         c=colors[order], linewidths=0, zorder=3)
        count = int(np.sum(life > step))
        bits = [f"step {step + 1}    {count} points"]
        if kind in ("truck", "both"):
            stats = truck_stats(body_at(worlds[(seat, "truck", world_key(parts[0][1]))], life, step),
                                parts[0][1])
            bits.append(f"spread {stats['spread']:.1f} m, {stats['height']:.1f} m high")
        if kind in ("bridge", "both"):
            bridge_part = parts[-1]
            stats = bridge_stats(body_at(worlds[(seat, "bridge", world_key(bridge_part[1]))], life, step),
                                 bridge_part[1])
            bits.append(f"{stats['length']:.0f} m long, {stats['height']:.1f} m high")
        caption = f"{number:02d}  {title}\n" + "\n".join(bits)
        plot.text(0.02, 0.04, caption, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    frames = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in frames]
    name = OUTPUT / f"mandel3d_julia_burst_{number:02d}.gif"
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    seconds = sum(durations) / 1000
    print(f"julia-burst {number:02d}  {title:<32} {seconds:4.1f} s   {name.name}", flush=True)
    # Measurements use the canonical centres. Translation along the road does not change them.
    report_steps = [half_step]
    if shown[-1] + 1 != half_step:
        report_steps.append(shown[-1] + 1)
    for step in report_steps:
        index = step - 1
        truck = truck_stats(body_at(worlds[(seat, "truck", world_key(truck_center))], life, index),
                            truck_center)
        bridge = bridge_stats(body_at(worlds[(seat, "bridge", world_key(bridge_center))], life, index),
                              bridge_center)
        print(f"    step {step:2d}   {truck_line(truck)}", flush=True)
        print(f"           {bridge_line(bridge)}", flush=True)
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
origin = np.array([C1, 0.0, 0.0])
rim = find_rim(origin, direction)
c = origin + DEPTH * rim * direction
starts = starting_ball()
place, life = orbits(starts, c)
body, axes, half = fit_start(starts)
still = int(np.sum(life == STEPS))
half_step = half_gone(life)

truck_center = np.array([0.0, TRUCK[2] / 2, 0.0])
bridge_center = np.array([0.0, DECK_Y + THICK / 2, 0.0])
both_truck = np.array([-26.0, TRUCK[2] / 2, 0.0])
both_bridge = np.array([12.0, DECK_Y + THICK / 2, 0.0])

raw_truck, truck_fit = lay_truck(place, body, axes, half, truck_center)
raw_bridge, bridge_fit = lay_bridge(place, body, axes, half, bridge_center)
raw_both_truck, _ = lay_truck(place, body, axes, half, both_truck)
raw_both_bridge, _ = lay_bridge(place, body, axes, half, both_bridge)

worlds = {}
printed_scales = {}
for mode in ("raw", "height", "deck", "box"):
    truck, bridge, scales = seat_worlds(raw_truck, raw_bridge, life, mode, truck_center[0])
    both_t, both_b, _ = seat_worlds(raw_both_truck, raw_both_bridge, life, mode, both_truck[0])
    worlds[(mode, "truck", world_key(truck_center))] = truck
    worlds[(mode, "bridge", world_key(bridge_center))] = bridge
    worlds[(mode, "truck", world_key(both_truck))] = both_t
    worlds[(mode, "bridge", world_key(both_bridge))] = both_b
    printed_scales[mode] = scales

thin = [k for k in range(3) if half[k] < FLAT * half[0]]
OUTPUT.mkdir(exist_ok=True)
print("Julia set 04, the burst. Bring the height down onto the deck.", flush=True)
print(f"c1={C1}, depth={DEPTH}, rim={rim:.3f}, c=({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f})", flush=True)
print(f"start: ball radius {RADIUS} at 0. Half-widths {half[0]:.3f}, {half[1]:.3f}, {half[2]:.3f}. "
      f"Thin axes: {'none' if not thin else thin}", flush=True)
print(f"Truck metres per unit {truck_fit[0]:.2f}, {truck_fit[1]:.2f}, {truck_fit[2]:.2f}. "
      f"Bridge metres per unit {bridge_fit[0]:.2f}, {bridge_fit[1]:.2f}, {bridge_fit[2]:.2f}.", flush=True)
print(f"Still at step {STEPS}: {still} of {POINTS}. Half gone at step {half_step}.", flush=True)
for mode, scales in printed_scales.items():
    if scales:
        text = ", ".join(f"{name} x{value:.3f}" for name, value in scales.items())
        print(f"  seat {mode}: {text}", flush=True)
print(flush=True)

for mode in ("raw", "height", "deck", "box"):
    print(f"seat {mode}", flush=True)
    for step in range(1, STEPS + 1):
        truck = truck_stats(body_at(worlds[(mode, "truck", world_key(truck_center))], life, step - 1),
                            truck_center)
        bridge = bridge_stats(body_at(worlds[(mode, "bridge", world_key(bridge_center))], life, step - 1),
                              bridge_center)
        mark = "  half" if step == half_step else ""
        print(f"  {step:2d}{mark}  n {truck['n']:3d}  spread {truck['spread']:6.2f}  "
              f"truck {truck['length']:5.1f} x {truck['width']:4.1f} x {truck['height']:5.1f}  "
              f"in {truck['inside']:3d}    "
              f"bridge {bridge['length']:5.1f} x {bridge['width']:4.1f} x {bridge['height']:5.1f}  "
              f"in {bridge['inside']:3d}  below {bridge['below']:3d}  above {bridge['above']:3d}",
              flush=True)
    print(flush=True)

for number, (title, changes) in enumerate(VARIANTS, start=1):
    render(number, title, changes, worlds, life, half_step)
print("\nSaved in", OUTPUT, flush=True)
