"""A procedural blue ASCII eye for the desktop."""

import math
import time

import numpy as np


CELL_W, CELL_H = 6, 8
COLS, ROWS = 154, 72
FPS = 40
PERIOD = 14.73
BACKGROUND = (3, 6, 12)
BLINKS = ((2.44, 0.074, 0.156), (5.87, 0.086, 0.171),
                   (9.93, 0.069, 0.137), (12.58, 0.081, 0.185))
GLYPHS = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "+": (0, 0, 4, 14, 4, 0, 0), "*": (0, 4, 21, 14, 21, 4, 0),
    "=": (0, 0, 14, 0, 14, 0, 0), "#": (10, 10, 31, 10, 31, 10, 10),
    "%": (17, 18, 2, 4, 8, 9, 17), "@": (14, 17, 23, 21, 23, 16, 14),
    "&": (12, 18, 20, 8, 21, 18, 13), "x": (0, 0, 0, 17, 10, 4, 10),
    "X": (17, 17, 10, 4, 10, 17, 17), "o": (0, 0, 14, 17, 17, 17, 14),
    "O": (14, 17, 17, 17, 17, 17, 14), "W": (17, 17, 17, 21, 21, 27, 17),
    "-": (0, 0, 0, 14, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 12, 12), ":": (0, 12, 12, 0, 12, 12, 0),
    "|": (12, 12, 12, 12, 12, 12, 12), "i": (0, 4, 0, 12, 4, 4, 14),
    "I": (14, 4, 4, 4, 4, 4, 14), "H": (17, 17, 17, 31, 17, 17, 17),
    "A": (14, 17, 17, 31, 17, 17, 17), "M": (17, 27, 21, 21, 17, 17, 17),
}
GLYPH_ID = {glyph: index for index, glyph in enumerate(GLYPHS)}
ATLAS = np.zeros((len(GLYPHS), CELL_H, CELL_W), dtype=np.uint8)
ATLAS[:, :7, :5] = (np.array(list(GLYPHS.values()))[:, :, None] >> np.arange(4, -1, -1)) & 1
PALETTE = ("..::", ":|:i|", "ii|iI|", "IiI|IA", "IIHAI#", "AH#IMA")
INK_ATLAS = ATLAS * 3
np.maximum(INK_ATLAS[:, 1:, :], ATLAS[:, :-1, :] * 2, out=INK_ATLAS[:, 1:, :])
np.maximum(INK_ATLAS[:, :-1, :], ATLAS[:, 1:, :], out=INK_ATLAS[:, :-1, :])
np.maximum(INK_ATLAS[:, :, 1:], ATLAS[:, :, :-1], out=INK_ATLAS[:, :, 1:])
np.maximum(INK_ATLAS[:, :, :-1], ATLAS[:, :, 1:], out=INK_ATLAS[:, :, :-1])
GAZE_STEPS = (
    (0, 0.48, -0.04), (0.39, 0.04, -0.18), (1.56, -0.72, -0.28),
    (2.70, -0.26, -0.16), (3.33, 0.86, 0.10), (4.19, -0.48, 0.52),
    (5.35, -0.65, 0.57), (6.71, -0.28, 0.38), (7.50, -0.52, 0.44),
    (8.12, -0.09, 0.42), (9.16, -0.80, -0.34), (9.98, -0.15, 0.34),
    (10.65, 0.012, 0.09), (13.37, -0.25, 0.11), (14.37, 0.48, -0.04),
)
BURSTS = (
    (0.38, 0.88, -1), (1.55, 0.36, 1), (3.33, 0.65, 1),
    (4.20, 0.48, -1), (6.68, 1, -1), (8.11, 0.35, 1),
    (9.16, 0.62, -1), (11.31, 0.46, 1), (13.50, 1, 1),
)
TIMES, GAZE_X, GAZE_Y = np.array(GAZE_STEPS).T


def smooth(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, amount):
    return a + (b - a) * amount


def spot(x, y, cx, cy, rx, ry):
    return np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))


def hash_coords(x, y, salt=0):
    mask = np.uint64(0xffffffff)
    x = (np.asarray(x, dtype=np.int64) + 1987).astype(np.uint64)
    y = (np.asarray(y, dtype=np.int64) + 457).astype(np.uint64)
    n = ((x * 0x9e3779b1) ^ (y * 0x85ebca6b) ^ np.uint64(salt)) & mask
    n = ((n ^ (n >> 16)) * 0x7feb352d) & mask
    n = ((n ^ (n >> 15)) * 0x846ca68b) & mask
    return (n ^ (n >> 16)) / 4294967296


def noise(x, y, salt):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = smooth(0, 1, x - i), smooth(0, 1, y - j)
    return mix(mix(hash_coords(i, j, salt), hash_coords(i + 1, j, salt), u),
               mix(hash_coords(i, j + 1, salt), hash_coords(i + 1, j + 1, salt), u), v)


def lid_geometry(x):
    u = (x + 0.005) / 0.433
    shape = np.maximum(0, 1 - u * u) ** 0.71
    center = 0.002 + 0.158 * x + 0.025 * u * u
    upper = shape * (0.174 - 0.032 * u + 0.014 * np.sin((u + 1) * 2.6))
    lower = shape * (0.177 + 0.012 * u)
    return u, center, upper, lower


def socket_texture(x, y, fold, upper, lower, base, grit, grain):
    """Shade the brow, eyelid folds, eye corners, and under-eye skin."""
    above = -fold - upper
    below = fold - lower
    warp = (base - 0.5) * 0.021 + 0.007 * np.sin(x * 23)
    fine = noise(x * 119, y * 112, 81)
    texture = 0.46 * grit + 0.35 * fine + 0.19 * grain
    broken = smooth(0.21, 0.80, texture)
    left_light = spot(x, y, -0.27, 0.21, 0.25, 0.15)
    right_light = spot(x, y, 0.42, 0.065, 0.16, 0.16)
    brow_light = spot(x, y, -0.12, -0.22, 0.35, 0.12)

    # Dark grooves separate the brighter lips of each fold.
    upper_margin = spot(x, above + warp * 0.30, 0.02, 0.018, 0.40, 0.016)
    upper_fold = spot(x, above - warp, -0.06, 0.066, 0.36, 0.022)
    upper_groove = spot(x, above - warp, -0.06, 0.091, 0.35, 0.013)
    brow_height = -0.253 + 0.23 * (x + 0.13) ** 2 + 0.10 * x
    brow = spot(x, y - brow_height + warp * 0.36, -0.075, 0, 0.34, 0.019)
    brow_hairs = smooth(0.16, 0.88, noise((x + (y - brow_height) * 0.57) * 100, y * 24, 37))

    lower_margin = spot(x, below - warp * 0.27, -0.10, 0.016, 0.39, 0.013)
    tear_trough = below + 0.021 * np.sin(7.5 * (x + 0.30)) + warp * 0.72
    lower_fold = spot(x, tear_trough, -0.20, 0.063, 0.32, 0.022)
    lower_groove = spot(x, tear_trough, -0.18, 0.087, 0.32, 0.014)
    second_fold = spot(x, tear_trough, -0.27, 0.112, 0.28, 0.018)
    cheek = spot(x, y, -0.26, 0.257, 0.23, 0.068)

    # Short creases fan away from each corner of the eye.
    corner_folds = np.zeros_like(x)
    for corner_x, corner_y, side in ((-0.434, -0.043, -1), (0.429, 0.095, 1)):
        spread = side * (x - corner_x)
        for slope, offset, length in ((-0.84, -0.019, 0.053),
                                      (0.27, 0.012, 0.072),
                                      (1.37, 0.044, 0.056)):
            distance = y - corner_y - offset - slope * spread - 0.42 * warp
            fold_light = spot(spread, distance, 0.018, 0, length, 0.013)
            np.maximum(corner_folds, fold_light, out=corner_folds)

    lash_roots = x + above * (0.54 + 0.63 * x)
    lashes = smooth(0.49, 0.96, np.cos(lash_roots * 215 + base * 2.7))
    lashes *= spot(x, above, 0.055, 0.029, 0.32, 0.025)

    outer = smooth(-0.010, 0.012, np.maximum(above, below))
    wash = (left_light * 0.77 + right_light * 0.63 + brow_light * 0.43) * (0.20 + 0.80 * broken)
    folds = (0.94 * lower_fold + 0.51 * second_fold + 0.83 * upper_fold
             + 0.68 * corner_folds) * (0.51 + 0.49 * broken)
    rim = (0.87 * lower_margin + 0.48 * upper_margin) * (0.37 + 0.63 * broken)
    glints = smooth(0.47, 0.80, texture) * (
        left_light * 0.63 + right_light * 0.71 + lower_margin * 0.51 + cheek * 0.46
    )
    brow_highlight = brow * (0.27 + 0.73 * brow_hairs)
    light = (wash[:, :, None] * (63, 32, 37)
             + folds[:, :, None] * (138, 76, 65)
             + rim[:, :, None] * (133, 81, 70)
             + glints[:, :, None] * (158, 122, 111)
             + brow_highlight[:, :, None] * (112, 62, 54))
    shadow = 1 - np.maximum.reduce((0.54 * upper_groove, 0.52 * lower_groove, 0.70 * lashes))
    lines = np.maximum.reduce((lower_fold, second_fold, upper_fold, corner_folds, brow * 0.78))
    return light * (outer * shadow)[:, :, None], (lines > 0.62) & (outer > 0.80)


def branching_veins(rows, cols):
    """Plant asymmetric, tapering vessels along the wet eyelid and in the corners."""
    rng = np.random.default_rng(194)
    coverage = np.zeros((rows, cols))
    t = np.linspace(0, 1, 42)
    aspect = rows * CELL_H / (cols * CELL_W)

    def stroke(start, end, width, opacity):
        delta = np.asarray(end) - start
        normal = np.array((-delta[1], delta[0])) / np.linalg.norm(delta)
        phase = rng.uniform(0, math.tau)
        twist = np.sin(t * math.pi) * (0.016 * np.sin(t * 7 + phase)
                                       + 0.005 * np.sin(t * 27 - phase))
        path = start + t[:, None] * delta + twist[:, None] * normal
        px = (path[:, 0] + 0.5) * cols - 0.5
        py = (path[:, 1] / aspect + 0.5) * rows - 0.5
        for cx, cy, age in zip(px, py, t):
            x0, x1 = max(0, int(cx) - 2), min(cols, int(cx) + 3)
            y0, y1 = max(0, int(cy) - 2), min(rows, int(cy) + 3)
            if x0 >= x1 or y0 >= y1:
                continue
            y, x = np.ogrid[y0:y1, x0:x1]
            radius = 0.40 + width * (1 - age * 0.81)
            distance = ((x - cx) ** 2 + (y - cy) ** 2) / radius ** 2
            pigment = np.exp(-distance * 1.6) * opacity * (1 - age * 0.62)
            patch = coverage[y0:y1, x0:x1]
            np.maximum(patch, pigment, out=patch)
        return path

    for side in (-1, 1):
        for index in range(7):
            x = side * rng.uniform(0.335, 0.427)
            _, center, upper, lower = lid_geometry(x)
            rim = center - upper if index % 2 else center + lower
            start = np.array((x, mix(rim, center, rng.uniform(0.03, 0.70))))
            end_x = x - side * rng.uniform(0.067, 0.218)
            _, middle, up, down = lid_geometry(end_x)
            end_y = mix(middle - up, middle + down, (index + rng.uniform(0.15, 0.85)) / 7)
            trunk = stroke(start, (end_x, end_y), rng.uniform(0.41, 0.93), rng.uniform(0.67, 0.96))
            for joint, rise in ((rng.integers(10, 19), -1), (rng.integers(21, 29), 1)):
                root = trunk[joint]
                tip = root + (-side * rng.uniform(0.022, 0.074), rise * rng.uniform(0.015, 0.063))
                twig = stroke(root, tip, rng.uniform(0.19, 0.45), rng.uniform(0.41, 0.67))
                if index % 3 == 0:
                    root = twig[18]
                    stroke(root, root + (-side * 0.036, -rise * 0.024), 0.19, 0.40)
    return coverage


def signal_noise(elapsed):
    phase = elapsed % PERIOD
    for start, strength, direction in BURSTS:
        age = phase - start
        if 0 <= age < 0.36:
            snap = smooth(0, 0.017, age) * (1 - smooth(0.046, 0.103, age))
            recoil = smooth(0.110, 0.134, age) * (1 - smooth(0.164, 0.226, age))
            echo = smooth(0.245, 0.267, age) * (1 - smooth(0.278, 0.36, age))
            return max(snap, recoil * 0.96, echo * 0.32) * strength, direction if age < 0.11 else -direction
    return 0, 1


def blink_amount(phase):
    for start, closing, opening in BLINKS:
        age = phase - start
        reopen = closing + 0.026
        if 0 <= age < reopen + opening:
            return smooth(0, closing, age) * (1 - smooth(reopen, reopen + opening, age))
    return 0


class Renderer:
    def __init__(self, rows=ROWS, cols=COLS):
        self.width, self.height = cols * CELL_W, rows * CELL_H
        row, col = np.indices((rows, cols))
        x = (col + 0.5) / cols - 0.5
        aspect = self.height / self.width
        y = ((row + 0.5) / rows - 0.5) * aspect
        u, center, upper, lower = lid_geometry(x)
        fold = y - center
        eye = (fold + upper > -0.006) & (lower - fold > -0.006) & (upper + lower > 0)
        self.eye = eye
        self.x, self.y = x[eye], y[eye]
        self.fold, self.upper, self.lower = fold[eye], upper[eye], lower[eye]
        base = noise(x * 17, y * 22, 5)
        grit = noise(x * 44, y * 51, 17)
        grain = hash_coords(col, row, 51)
        self.grit, self.grain = grit[eye], grain[eye]
        upper_shadow = np.exp(-((fold + upper + 0.015) ** 2) / 0.0011)
        lower_shadow = np.exp(-((fold - lower - 0.014) ** 2) / 0.00094)
        corners = smooth(0.68, 1.14, np.abs(u))
        skin_light = (1.04 * spot(x, y, -0.321, 0.224, 0.133, 0.097)
                      + 0.65 * spot(x, y, -0.155, 0.282, 0.196, 0.072)
                      + 0.73 * spot(x, y, 0.425, 0.026, 0.086, 0.109)
                      + 0.44 * spot(x, y, 0.50, -0.118, 0.109, 0.067)
                      + 0.38 * spot(x, y, -0.468, -0.275, 0.139, 0.069)
                      + 0.18 * spot(x, y, 0.147, -0.282, 0.28, 0.065))
        ridge = 0.5 + 0.5 * np.sin((y + 0.16 * x + base * 0.041) * 173)
        porous = smooth(0.29, 0.77, 0.46 * base + 0.31 * grit + 0.23 * noise(x * 112, y * 132, 91))
        shadow = 1 - 0.92 * np.maximum(upper_shadow, lower_shadow) * (1 - corners)
        light = skin_light * porous * shadow * (0.66 + 0.34 * ridge)
        sparkle = smooth(0.21, 0.64, light * (0.60 + 0.81 * grain))
        warmth = 5 * grit + 25 * light
        self.skin = np.stack((1.8 + warmth + 211 * sparkle,
                              0.7 + 0.27 * warmth + 177 * sparkle,
                              1.8 + 0.44 * warmth + 170 * sparkle), axis=-1)
        skin_light, crease_mask = socket_texture(x, y, fold, upper, lower, base, grit, grain)
        self.skin += skin_light
        value = self.skin @ (0.33, 0.44, 0.23)
        shimmer = value * smooth(45, 165, value)
        self.skin = (value[:, :, None] * (0.52, 0.71, 0.99)
                     + shimmer[:, :, None] * (0.11, 0.095, 0.035) + (1, 3, 8))
        self.skin_under_eye = self.skin[eye]
        glow = (1 - smooth(0.01, 0.29, np.abs(y + 0.042))) * 13
        corner_tint = smooth(0.76, 1.03, np.abs(u))
        veins = np.minimum(branching_veins(rows, cols) * 1.30 + corner_tint * 0.15, 1)
        self.sclera = np.stack((217 + glow - 132 * veins,
                                233 + glow - 110 * veins,
                                248 + glow - 73 * veins), axis=-1)[eye]
        lid_distance = np.minimum(fold + upper, lower - fold)
        self.orbit = spot(x, lid_distance, 0.002, -0.021, 0.54, 0.074)
        self.orbit *= 0.63 + 0.37 * smooth(0.22, 0.83, 0.5 * grit + 0.5 * grain)
        self.normal_x = self.x / 0.52
        self.normal_y = self.y / 0.52
        self.normal_z = np.sqrt(np.maximum(0, 1 - self.normal_x ** 2 - self.normal_y ** 2))
        self.ink_row, self.ink_col = np.ogrid[:rows, :cols]
        tint = (base - 0.5) * 0.16 + (grit - 0.5) * 0.26 + (grain - 0.5) * 0.23
        self.sclera_gain = (1 - 0.36 * smooth(0.63, 1, np.abs(u)) + tint)[eye]
        self.edge_gain = (1 - 0.31 * smooth(0.34, 0.55, np.abs(x))
                          - 0.20 * smooth(0.22, 0.32, np.abs(y)))[:, :, None]
        glyph_seed = hash_coords(col, row, 242)
        self.glyphs = np.array([
            np.array([GLYPH_ID[c] for c in alphabet])[(glyph_seed * len(alphabet)).astype(int)]
            for alphabet in PALETTE
        ])
        crease_alphabet = np.array([GLYPH_ID[c] for c in "-==xX%"])
        crease_ids = crease_alphabet[(glyph_seed * len(crease_alphabet)).astype(int)]
        self.glyphs[:5, crease_mask & ~eye] = crease_ids[crease_mask & ~eye]
        self.row, self.col = row, col

        angle = np.arange(2048) * math.tau / 2048
        ix, iy = np.cos(angle), np.sin(angle)
        self.coarse = noise(ix * 2.2 + 8, iy * 2.2, 56).astype(np.float32)
        self.fine = (0.60 * noise(ix * 7.7, iy * 7.7, 72) + 0.40 * noise(ix * 16.5, iy * 16.5, 64)).astype(np.float32)
        self.fibers = noise(ix * 46, iy * 46, 29).astype(np.float32)

    def shade_iris(self, r, angle, pupil_radius, bins, fiber, broad, lobes, grit):
        distance = r - pupil_radius
        growth = smooth(0.035, 0.50, distance)
        bend = (0.055 * np.sin(angle * 5 + r * 7.0) + 0.023 * np.sin(angle * 17 - r * 8.0)) * growth
        curved = (bins + np.rint(bend * len(self.fibers) / math.tau).astype(int)) % len(self.fibers)
        ribs = mix(lobes, self.fine[curved], growth)
        threads = mix(fiber, self.fibers[curved], growth * 0.76)
        light = 0.49 + 0.26 * (broad - 0.5) + 0.43 * (ribs - 0.5) + 0.31 * (threads - 0.5)
        light += 0.055 * np.cos(angle - 0.9) + 0.065 * (grit - 0.5)
        tone = mix(np.array((23, 71, 160)), np.array((131, 186, 248)), smooth(0.12, 0.86, light)[:, None])

        # The collar follows the fibers, with a gradual fade on either side.
        collar_radius = 0.102 + 0.025 * (ribs - 0.5) + 0.010 * np.sin(angle * 13)
        collar = np.exp(-((distance - collar_radius) / 0.072) ** 2)
        highlights = smooth(0.45, 0.83, 0.66 * threads + 0.34 * ribs) * smooth(0.065, 0.17, distance)
        tone += (collar * (0.60 + 0.40 * ribs))[:, None] * (2, 20, 27)
        tone += highlights[:, None] * (33, 42, 35)
        tone = mix(np.array((7, 24, 68)), tone, smooth(-0.032, 0.117, distance)[:, None])

        edge = 0.983 + 0.010 * np.sin(angle * 11 + broad * 2)
        limbus = 1 - 0.65 * smooth(edge - 0.115, edge + 0.01, r)
        rim = smooth(edge - 0.024, edge + 0.045, r)
        return tone * limbus[:, None], rim

    def shade_eye(self, elapsed, gaze, velocity, blink, signal, reflex=0):
        x, y = self.x, self.y
        gaze_x, gaze_y = gaze
        shudder = signal * math.sin(elapsed * 96)
        # Rotate the visible hemisphere so the iris foreshortens as the gaze turns.
        yaw, pitch = 0.38 * gaze_x + 0.01 * shudder, 0.17 * gaze_y - 0.007 * shudder
        sy, cy = math.sin(yaw), math.cos(yaw)
        sp, cp = math.sin(pitch), math.cos(pitch)
        iris_x, iris_y = 0.52 * sy * cp, 0.52 * sp
        depth = self.normal_z * cy + self.normal_x * sy
        dx = 0.52 * (self.normal_x * cy - self.normal_z * sy)
        dy = 0.52 * (self.normal_y * cp - depth * sp)
        radius = np.hypot(dx, dy) / 0.278
        pupil_radius = (0.418 + 0.032 * math.sin(elapsed * 1.35)
                        + 0.019 * min(1, math.hypot(*velocity) * 0.18) - 0.036 * signal)
        pupil_radius += 0.047 - 0.17 * reflex
        pupil = 1 - smooth(pupil_radius - 0.056, pupil_radius + 0.076, radius)
        iris = radius < 1.039
        fibers_visible = iris & (pupil < 1)
        r = radius[fibers_visible]
        angle = np.arctan2(dy[fibers_visible], dx[fibers_visible]) + math.pi
        twist = 0.125 * np.sin(r * 5.5 + angle * 7) * (1 - r)
        bins = np.floor((angle + twist) * 2048 / math.tau).astype(int) & 2047
        split = (bins + np.floor(10 * np.sin(r * 8.2 + angle * 3) + 0.5).astype(int)) & 2047
        fiber, broad, lobes = self.fibers[split], self.coarse[bins], self.fine[bins]
        grit = self.grit[fibers_visible]
        iris_tone, rim = self.shade_iris(r, angle, pupil_radius, bins, fiber, broad, lobes, grit)
        black = np.array((1, 3, 10))
        eye_color = self.sclera.copy()
        eye_color[iris] = black
        iris_color = mix(black, iris_tone, (1 - pupil[fibers_visible])[:, None])
        eye_color[fibers_visible] = mix(iris_color, self.sclera[fibers_visible], rim[:, None])

        glint_x = iris_x - 0.024 - 0.047 * gaze_x
        glint_y = iris_y - 0.049 - 0.014 * gaze_y
        glint_gain = 0.93 + 0.12 * math.sin(elapsed * 11.6) + 0.54 * signal
        # A soft reflection with a smaller cool spot below and to its side.
        glint_x -= 0.013 * gaze_x
        glint_y -= 0.010 * gaze_y
        spec = glint_gain * (0.72 * spot(x, y, glint_x, glint_y, 0.038, 0.032)
                             + 0.90 * spot(x, y, glint_x - 0.004, glint_y - 0.006, 0.024, 0.018))
        reflected = spot(x, y, glint_x + 0.049, glint_y + 0.036, 0.017, 0.015) * iris
        eye_color += reflected[:, None] * (64, 83, 101)
        glint = np.column_stack((225 + self.grain * 30, np.full_like(x, 226), np.full_like(x, 197)))
        glint += (-28, 9, 58)
        eye_color += (spec * iris)[:, None] * glint
        glass = iris * pupil * 0.065 * spot(x, y, iris_x + 0.06, iris_y + 0.053, 0.041, 0.044)
        eye_color += glass[:, None] * (55, 93, 139)

        upper = self.fold + self.upper - blink * (self.upper + 0.76 * self.lower)
        lower = self.lower * (1 - blink * 0.24) - self.fold
        return self.shade_lids(eye_color, upper, lower, blink)

    def shade_lids(self, eye_color, upper, lower, blink):
        lid = smooth(-0.006, 0.006, np.minimum(upper, lower))
        exposed = smooth(0, 0.032, upper) * smooth(0, 0.027, lower)
        key_light = 0.90 + 0.14 * spot(self.x, self.y, -0.10, -0.065, 0.31, 0.15)
        shade = (0.07 + 0.93 * exposed) * self.sclera_gain * key_light

        wet_edge = np.exp(-((lower - 0.010) / 0.010) ** 2) * smooth(0.003, 0.022, upper)
        wet_edge *= (0.25 + 0.75 * self.grit) * (1 - 0.8 * smooth(0.25, 0.44, abs(self.x)))
        lit_eye = eye_color * shade[:, None] + wet_edge[:, None] * (43, 84, 120)
        skin = self.skin_under_eye
        if blink > 0.01:
            # The closed lid's crease travels with its leading edge.
            crease = np.exp(-((upper + 0.025) / 0.017) ** 2) * (0.27 + 0.73 * self.grit)
            fold_light = blink * crease * (1 - smooth(0.25, 0.45, abs(self.x)))
            skin = skin + fold_light[:, None] * (69, 109, 153)
        return mix(skin, lit_eye, lid[:, None])

    def orbit_distort(self, grid, colors, elapsed, amount, direction):
        """Shake short rows of glyphs across the eyelid folds during a signal burst."""
        rows, cols = grid.shape
        y, x = self.row, self.col
        tick = math.floor(elapsed * 28)
        strip = hash_coords(x // 13, y // 2, tick + 183)
        band = hash_coords(tick, y // 2, 752)
        tear_at = rows * (0.35 + hash_coords(tick, 8, 152) * 0.31)
        tear = (np.abs(y - tear_at) <= 1) * amount
        jitter = self.orbit * amount
        drag = np.rint(direction * (jitter * (strip - 0.47) * 11 + tear * 3)).astype(int)
        lift = np.rint(jitter * (band - 0.5) * 3).astype(int)
        cx = np.clip(x + drag, 0, cols - 1)
        cy = np.clip(y + lift, 0, rows - 1)
        separation = np.rint(jitter * (2.5 + 3.5 * strip) + tear * 2).astype(int) * direction
        indigo_x = np.clip(cx + separation, 0, cols - 1)
        cyan_x = np.clip(cx - separation, 0, cols - 1)
        indigo_grid = grid[cy, indigo_x]
        cyan_grid = grid[cy, cyan_x]
        strength = np.minimum(0.94, jitter * (0.77 + 0.51 * strip) + 0.39 * tear)
        strength *= separation != 0
        indigo = colors[cy, indigo_x, 2] * strength * (indigo_grid != 0)
        cyan = colors[cy, cyan_x, 2] * strength * (cyan_grid != 0)
        core_grid = grid[cy, cx]
        core = colors[cy, cx] * (1 - 0.27 * jitter - 0.35 * tear)[:, :, None]
        ghosts = np.stack((np.maximum(0.46 * indigo, 0.16 * cyan),
                           np.maximum(0.38 * indigo, 0.92 * cyan),
                           np.maximum(indigo, 0.99 * cyan)), axis=-1)
        ghost_grid = np.where(indigo >= cyan, indigo_grid, cyan_grid)
        show_ghost = np.maximum(indigo, cyan) > np.maximum(16, core[:, :, 2] * (core_grid != 0) * 1.05)
        return np.where(show_ghost, ghost_grid, core_grid), np.maximum(core, ghosts).astype(np.uint8)

    def render_cells(self, elapsed, gaze, velocity, signal, reflex=0):
        phase = elapsed % PERIOD
        blink = blink_amount(phase)
        colors = self.skin.copy()
        colors[self.eye] = self.shade_eye(elapsed, gaze, velocity, blink, signal, reflex)
        colors = np.clip(colors * self.edge_gain, 0, 255).astype(np.uint8)
        intensity = (colors @ (0.26, 0.48, 0.26)) / 255
        bucket = np.minimum(len(self.glyphs) - 1, (np.sqrt(intensity) * 6.4).astype(int))
        grid = np.where(intensity >= 0.035, self.glyphs[bucket, self.row, self.col], GLYPH_ID[" "])
        return grid, colors

    def render(self, elapsed, gaze, velocity, touch_age=math.inf):
        signal, direction = signal_noise(elapsed)
        reflex = smooth(0.0, 0.10, touch_age) * (1 - smooth(0.22, 0.91, touch_age))
        hit = 0.86 * smooth(0.0, 0.024, touch_age) * (1 - smooth(0.09, 0.22, touch_age))
        if hit > signal:
            signal = hit
            direction = 1 if gaze[0] >= 0 else -1
        grid, colors = self.render_cells(elapsed, gaze, velocity, signal, reflex)
        if signal > 0.055:
            grid, colors = self.orbit_distort(grid, colors, elapsed, signal, direction)
        return self.draw_glyphs(grid, colors)

    def draw_glyphs(self, grid, colors):
        # Store each ink level in one RGBX pixel for a single lookup per dot.
        inks = np.empty((*grid.shape, 4), dtype="<u4")
        inks[:, :, 0] = int.from_bytes(bytes(BACKGROUND), "little")
        for level, rgb in enumerate((colors >> 2, colors // 3, colors), start=1):
            red, green, blue = rgb.astype(np.uint32).transpose(2, 0, 1)
            inks[:, :, level] = red | (green << 8) | (blue << 16)
        bitmap = inks[self.ink_row[..., None, None], self.ink_col[..., None, None], INK_ATLAS[grid]]
        return bitmap.transpose(0, 2, 1, 3).copy().view(np.uint8).reshape(self.height, self.width, 4)


class Playback:
    def __init__(self, initial_x=GAZE_X[0]):
        self.elapsed = 0.0
        self.initial_x = initial_x
        self.gaze = np.array((initial_x, GAZE_Y[0]))
        self.velocity = np.zeros(2)

    def advance(self, dt, pointer):
        self.elapsed += dt
        if pointer is None:
            index = np.searchsorted(TIMES, self.elapsed % PERIOD, side="right") - 1
            target_x = self.initial_x if index in (0, len(TIMES) - 1) else GAZE_X[index]
            target = (target_x + 0.014 * math.sin(self.elapsed * 3.9),
                      GAZE_Y[index] + 0.021 * math.sin(self.elapsed * 2.7))
        else:
            target = pointer

        rate, damping = 22, 0.72
        omega = rate * math.sqrt(1 - damping * damping)
        attenuation = damping * rate
        offset = self.gaze - target
        sin, cos = math.sin(omega * dt), math.cos(omega * dt)
        falloff = math.exp(-attenuation * dt)
        impulse = (self.velocity + attenuation * offset) / omega
        position = offset * cos + impulse * sin
        self.gaze = target + falloff * position
        self.velocity = falloff * ((impulse * cos - offset * sin) * omega - attenuation * position)


def hex_color(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


class Window:
    def __init__(self):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.renderer = Renderer()
        self.image = Image
        self.root = tk.Tk()
        self.root.title("Blue ASCII Eye")
        self.root.resizable(False, False)
        native_width, native_height = self.renderer.width, self.renderer.height
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        scale = min(1, max(1, screen_width - 40) / native_width,
                    max(1, screen_height - 100) / native_height)
        width, height = max(1, round(native_width * scale)), max(1, round(native_height * scale))
        self.size = width, height
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2
        self.root.geometry(f"{width}x{height}+{x}+{y}")

        canvas = tk.Canvas(self.root, width=width, height=height, bg=hex_color(BACKGROUND),
                           borderwidth=0, highlightthickness=0)
        canvas.pack()
        self.photo = ImageTk.PhotoImage("RGB", self.size)
        canvas.create_image(0, 0, image=self.photo, anchor="nw")
        canvas.bind("<Motion>", self.aim)
        canvas.bind("<Leave>", self.release_pointer)
        canvas.bind("<Button-1>", self.react)
        canvas.bind("<Double-Button-1>", self.replay)
        self.root.bind("<FocusOut>", self.release_pointer)
        self.root.bind("<space>", self.toggle_pause)
        self.root.bind("<KeyPress-r>", self.replay)
        self.root.bind("<KeyPress-R>", self.replay)
        self.root.bind("<Escape>", self.close)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.playback = Playback(initial_x=-0.27)
        self.pointer = None
        self.last_click = -math.inf
        self.paused = False
        self.last_frame = time.perf_counter()
        self.next_frame = self.last_frame
        self.draw()
        self.frame_job = self.root.after(1, self.frame)

    def aim(self, event):
        width, height = self.size
        self.pointer = np.clip(((event.x - width / 2) / (width * 0.46),
                                (event.y - height / 2) / (height * 0.51)), -1, 1)

    def react(self, event):
        self.aim(event)
        self.last_click = self.playback.elapsed

    def release_pointer(self, _):
        self.pointer = None

    def toggle_pause(self, _):
        self.paused = not self.paused
        self.last_frame = time.perf_counter()
        return "break"

    def replay(self, _):
        self.playback = Playback(initial_x=-0.27)
        self.pointer = None
        self.last_click = -math.inf
        self.paused = False
        self.last_frame = time.perf_counter()
        self.draw()
        return "break"

    def close(self, _=None):
        self.root.after_cancel(self.frame_job)
        self.root.destroy()

    def draw(self):
        playback = self.playback
        pixels = self.renderer.render(playback.elapsed, playback.gaze, playback.velocity,
                                      playback.elapsed - self.last_click)
        size = (self.renderer.width, self.renderer.height)
        image = self.image.frombuffer("RGBX", size, pixels, "raw", "RGBX", 0, 1)
        if size != self.size:
            image = image.resize(self.size, self.image.Resampling.HAMMING)
        self.photo.paste(image)

    def frame(self):
        start = time.perf_counter()
        delta, self.last_frame = start - self.last_frame, start
        if not self.paused:
            self.playback.advance(min(delta, 0.07), self.pointer)
            self.draw()
        self.next_frame = max(self.next_frame + 1 / FPS, start)
        delay = max(1, round((self.next_frame - time.perf_counter()) * 1000))
        self.frame_job = self.root.after(delay, self.frame)


if __name__ == "__main__":
    Window().root.mainloop()
