"""3D Mandelbrot experiment: length and angle checks for squaring rules.

No pictures. Prints the numbers used in the README and the posts.

A rule is a multiplication table for three units x, y, z in which x acts
as 1 (x*x = x, x*y = y, x*z = z) and y*y = -x. The table is fixed by the
three products  z*z,  y*z  (and y*y), each given as a 3D vector (x, y, z parts).

Length check:  square every unit vector; the exact rule would give length 1.
               "ratio" = longest / shortest result.
Angle check:   how unevenly squaring stretches the neighborhood of a point.
               1 = angles preserved (as complex squaring in 2D does).

Needs:  pip install numpy          (scipy only if RUN_TABLE_SEARCH is True)
"""
import numpy as np

SAMPLES = 200_000          # random unit vectors for the length check
ANGLE_SAMPLES = 40_000     # random unit vectors for the angle check
RUN_TABLE_SEARCH = False   # slow (about a minute): search all tables for less angle distortion

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])

# Outer radius / inner radius of the regular solids = width of each "band".
BANDS = [("dodecahedron", 1.2584), ("cube", 3 ** 0.5), ("tetrahedron", 3.0)]


def unit_vectors(count, seed):
    points = np.random.default_rng(seed).normal(size=(count, 3))
    return points / np.linalg.norm(points, axis=1)[:, None]


POINTS = unit_vectors(SAMPLES, seed=0)
ANGLE_POINTS = unit_vectors(ANGLE_SAMPLES, seed=1)


def square(points, zz, yz, yy=-X):
    """Square each row of points under the table (yy = y*y, zz = z*z, yz = y*z)."""
    a, b, c = (points[:, k, None] for k in range(3))
    return (a * a * X + b * b * yy + c * c * zz
            + 2 * a * b * Y + 2 * a * c * Z + 2 * b * c * yz)


def length_range(zz, yz, yy=-X, points=POINTS):
    """Shortest and longest square of a unit vector."""
    lengths = np.linalg.norm(square(points, zz, yz, yy), axis=1)
    return lengths.min(), lengths.max()


def length_ratio(zz, yz, yy=-X, points=POINTS):
    low, high = length_range(zz, yz, yy, points)
    return high / low


def angle_distortion(zz, yz, yy=-X, points=ANGLE_POINTS):
    """Per point: largest / smallest stretch of the squaring map near that point."""
    a, b, c = (points[:, k, None] for k in range(3))
    jacobian = 2 * np.stack([points,
                             b * yy + a * Y + c * yz,
                             c * zz + a * Z + b * yz], axis=2)
    stretch = np.linalg.svd(jacobian, compute_uv=False)
    return stretch[:, 0] / np.maximum(stretch[:, 2], 1e-12)


def band_name(ratio):
    for name, limit in BANDS:
        if ratio <= limit + 1e-3:
            return name
    return "none"


def report(label, zz, yz):
    low, high = length_range(zz, yz)
    distortion = angle_distortion(zz, yz)
    print(f"{label:38s} {low:6.3f} {high:6.3f} {high / low:6.3f}   {band_name(high / low):13s}"
          f" {np.median(distortion):6.2f} {100 * np.mean(distortion < 1.5):5.0f}%")


HEADER = f"{'rule':38s} {'short':>6s} {'long':>6s} {'ratio':>6s}   {'fits band':13s} {'angle':>6s} {'<1.5':>6s}"

print("1. Rules compared (length of the square of a unit vector; angle distortion, median)")
print(HEADER)
report("z2 = -x,         yz = 0      (exact)", -X, 0 * X)
for t in (0.1, 0.3, 1.0):
    report(f"z2 = -x - {t:g}y,".ljust(17) + "yz = 0", -X - t * Y, 0 * X)
for t in (0.1, 0.3, 1.0):
    report(f"z2 = -x - {t:g}y,".ljust(17) + f"yz = {t / 2:g}z".ljust(12) + "(best)", -X - t * Y, t / 2 * Z)
report("z2 = -y,         yz = 0", -Y, 0 * X)
report("z2 = -y,         yz = .707y + .707z", -Y, 0.707 * Y + 0.707 * Z)
report("z2 = -y,         yz = y", -Y, Y)

print("\n2. Scan of t for z2 = -x - t*y  (angle distortion: median, share of directions under 1.5)")
print("     t    yz = 0            yz = (t/2)z       length ratio: yz = 0, yz = (t/2)z, sqrt(1 + t*t)")
for t in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.764, 1.0, 1.414, 2.0):
    plain = angle_distortion(-X - t * Y, 0 * X)
    best = angle_distortion(-X - t * Y, t / 2 * Z)
    print(f"  {t:5.3f}   {np.median(plain):5.2f}  {100 * np.mean(plain < 1.5):3.0f}%"
          f"       {np.median(best):5.2f}  {100 * np.mean(best < 1.5):3.0f}%"
          f"        {length_ratio(-X - t * Y, 0 * X):6.3f}  {length_ratio(-X - t * Y, t / 2 * Z):6.3f}"
          f"  {(1 + t * t) ** 0.5:6.3f}")

print("\n3. Which yz keep the length ratio inside a band (one part of yz varied, the others fixed)")
small = unit_vectors(20_000, seed=3)
grid = np.round(np.arange(-1.5, 1.5001, 0.005), 3)
for t, band, limit in ((0.1, "dodecahedron", 1.2584), (0.3, "dodecahedron", 1.2584), (1.0, "cube", 3 ** 0.5 + 1e-4)):
    print(f"  z2 = -x - {t:g}y, {band} band (ratio up to {limit:.3f})")
    for center, label in ((0 * X, "around yz = 0"), (t / 2 * Z, f"around yz = {t / 2:g}z")):
        ranges = []
        for part, axis in zip("xyz", (X, Y, Z)):
            base = center - axis * (center @ axis)
            allowed = [s for s in grid if length_ratio(-X - t * Y, base + s * axis, points=small) <= limit]
            ranges.append(f"{part} part {min(allowed) + 0.0:6.3f} .. {max(allowed) + 0.0:6.3f}" if allowed else f"{part} part none")
        print(f"    {label:20s} " + "   ".join(ranges))

print("\n4. Angle doubling (double both spherical angles, square the length), for comparison")
sine = np.linspace(-1, 1, 2_000_002)[1:-1]            # sine of the elevation: uniform on a sphere
sideways = np.abs((1 - 2 * sine ** 2) / np.sqrt(1 - sine ** 2))
doubling = np.maximum(sideways, 1) / np.minimum(sideways, 1)
table = 1 / np.abs(sine)                               # exact formula for z2 = -x, yz = 0
print(f"  angle doubling      median {np.median(doubling):5.2f}   under 1.5: {100 * np.mean(doubling < 1.5):3.0f}%")
print(f"  best table (t = 0)  median {np.median(table):5.2f}   under 1.5: {100 * np.mean(table < 1.5):3.0f}%")
print("  complex squaring    median  1.00   under 1.5: 100%")

if RUN_TABLE_SEARCH:
    from scipy.optimize import minimize

    print("\n5. Search over all tables (y*y, z*z, y*z free) for the lowest median angle distortion")
    few = unit_vectors(6_000, seed=1)

    def median_distortion(q):
        return np.median(angle_distortion(q[3:6], q[6:9], yy=q[0:3], points=few))

    start = np.concatenate([-X, -X, 0 * X])
    best_value, best_table = median_distortion(start), start
    print(f"  starting table (y2 = -x, z2 = -x, yz = 0): {best_value:.3f}")
    rng = np.random.default_rng(7)
    starts = [start] + [start + rng.normal(scale=0.5, size=9) for _ in range(6)] \
                     + [rng.normal(scale=1.0, size=9) for _ in range(6)]
    for guess in starts:
        result = minimize(median_distortion, guess, method="Nelder-Mead",
                          options=dict(maxiter=1500, xatol=1e-4, fatol=1e-5))
        if result.fun < best_value:
            best_value, best_table = result.fun, result.x
    print(f"  best found: {best_value:.3f}  with y2, z2, yz = {np.round(best_table, 3)}")
