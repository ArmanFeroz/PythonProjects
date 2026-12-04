"""Cat Eye -> Space -> Paw, drawn entirely with characters.

Run:   pip install numpy
       python cat_eye.py
Keys:  Space = pause, F11 = fullscreen, Esc = quit
"""
import time
import tkinter as tk
import tkinter.font as tkfont

import numpy as np

COLS, ROWS = 150, 56          # character grid (lower it if the animation is slow)
FONT_SIZE = 9
FPS = 24
RAMP = np.array(list(" .:-=+*rjxnuvczXYUJCLQ0OZmwqpdbkhao#MW&8B@"))
LEVELS = 8                    # colour steps per channel

rng = np.random.default_rng(7)


# ---------- helpers ----------
def smooth(a, b, x):
    """0 below a, 1 above b, smooth in between."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, m):
    return a + (b - a) * m[..., None]


def rgb(r, g, b):
    return np.array([r, g, b], dtype=np.float32)


def noise(x, y):
    """Cheap smooth pseudo-noise in roughly 0..1."""
    n = (np.sin(x * 1.7 + y * 2.3) + np.sin(x * 3.1 - y * 1.9 + 2.0)
         + np.sin(x * 5.3 + y * 4.1 + 4.0) * 0.5)
    return n / 5.0 + 0.5


# ---------- scene 1: the eye ----------
def eye_scene(X, Y, t, openness, gx, gy, pupil, zoom):
    """openness 0..1, (gx, gy) gaze, pupil = half-width, zoom >= 1."""
    # zoom towards the pupil
    x = (X - gx) / zoom + gx
    y = (Y - gy) / zoom + gy

    # fur: streaks flowing outwards from the eye
    ang = np.arctan2(y, x)
    rad = np.hypot(x * 0.75, y)
    strands = noise(ang * 22, rad * 5) * 0.7 + noise(ang * 47, rad * 11) * 0.5
    fur_light = np.clip(strands - 0.15, 0, 1) * (0.35 + 0.65 * smooth(0.3, 1.2, rad))
    img = rgb(0.20, 0.17, 0.19) * fur_light[..., None]

    # almond-shaped opening between two eyelid curves
    half_w = 1.35
    u = x / half_w
    arch = np.clip(1 - u * u, 0, 1)
    upper = -0.78 * arch * openness - 0.10 * u
    lower = 0.66 * arch * openness - 0.10 * u
    inside_d = np.minimum(y - upper, lower - y)      # > 0 inside the eye
    in_eye = smooth(-0.01, 0.02, inside_d) * (np.abs(u) < 1) * min(1, openness * 8)

    # iris
    ix, iy = x - gx, y - gy
    r = np.hypot(ix, iy)
    th = np.arctan2(iy, ix)
    fibres = noise(th * 18 + np.sin(r * 9), r * 4) * 0.6 + noise(th * 41, r * 9 - t * 0.6) * 0.6
    iris = mix(rgb(0.72, 0.38, 0.03), rgb(0.08, 0.44, 0.22), smooth(0.20, 0.55, r))
    iris = mix(iris, rgb(0.02, 0.17, 0.20), smooth(0.55, 0.85, r))
    iris = iris * (0.35 + 0.85 * fibres)[..., None]
    iris = iris * (1 - 0.75 * smooth(0.72, 0.90, r))[..., None]   # dark outer ring
    iris = mix(iris, rgb(0.10, 0.07, 0.05), smooth(0.86, 0.94, r))  # corners

    # vertical slit pupil
    pr = np.hypot(ix / pupil, iy / 0.68)
    iris = iris * smooth(0.90, 1.12, pr)[..., None]

    # shadow cast by the upper lid
    iris = iris * (0.35 + 0.65 * smooth(0.0, 0.22, y - upper))[..., None]

    # glints
    for hx, hy, hr, power in ((-0.20, -0.24, 0.11, 1.0), (0.22, 0.20, 0.05, 0.7)):
        glint = 1 - smooth(hr * 0.5, hr, np.hypot(ix - hx, (iy - hy) * 1.3))
        iris = mix(iris, rgb(0.75, 0.82, 0.90), glint * power)

    img = mix(img, iris, in_eye)

    # dark eyeliner around the lids
    liner = (1 - smooth(0.02, 0.09, np.abs(inside_d))) * (np.abs(u) < 1.04)
    return img * (1 - 0.92 * liner)[..., None]


# ---------- scene 2: space ----------
N_STARS = 600
star_xy = rng.uniform(-2.2, 2.2, (N_STARS, 2))
star_z = rng.uniform(0, 1, N_STARS)


def splat(img, x, y, bright, colour, half_x, half_y):
    """Light up the grid cells under a set of points."""
    col = ((x / half_x + 1) * 0.5 * (COLS - 1)).round().astype(int)
    row = ((y / half_y + 1) * 0.5 * (ROWS - 1)).round().astype(int)
    ok = (col >= 0) & (col < COLS) & (row >= 0) & (row < ROWS)
    np.maximum.at(img, (row[ok], col[ok]), (colour * bright[:, None])[ok].astype(np.float32))


def space_scene(X, Y, t, half_x, half_y):
    r = np.hypot(X, Y * 1.5)
    th = np.arctan2(Y * 1.5, X)

    # spiral galaxy
    arms = 0.5 + 0.5 * np.cos(2 * th - 7 * np.log(r + 0.08) + t * 1.6)
    glow = arms ** 3 * np.exp(-r * 1.9) * (0.5 + noise(X * 9, Y * 9))
    img = mix(rgb(0.46, 0.10, 0.48), rgb(0.07, 0.17, 0.55), smooth(0.1, 0.9, r)) * glow[..., None]
    img += rgb(0.65, 0.45, 0.55) * np.exp(-(r / 0.16) ** 2)[..., None]

    # warp-speed stars, with short trails
    z = (star_z - t * 0.22) % 1.0 + 0.08
    colour = np.tile(rgb(0.48, 0.55, 0.78), (N_STARS, 1))
    for k in range(3):
        zz = z + k * 0.018
        bright = np.clip(1.15 - z, 0, 1) * (1 - k * 0.3)
        splat(img, star_xy[:, 0] * 0.3 / zz, star_xy[:, 1] * 0.3 / zz,
              bright, colour, half_x, half_y)
    return np.clip(img, 0, 1)


# ---------- scene 3: paw ----------
#        centre x, centre y, radius x, radius y
BEANS = [(-0.68, -0.18, 0.14, 0.20), (-0.27, -0.58, 0.15, 0.22),
         (0.27, -0.58, 0.15, 0.22), (0.68, -0.18, 0.14, 0.20),
         (0.00, 0.34, 0.34, 0.27), (-0.23, 0.48, 0.20, 0.19),
         (0.23, 0.48, 0.20, 0.19)]

N_DUST = 900
dust_from = rng.uniform(-2.0, 2.0, (N_DUST, 2))


def paw_targets():
    pts = []
    while len(pts) < N_DUST:
        p = rng.uniform(-0.85, 0.85, 2)  # rejection sample
        if any(((p[0] - cx) / rx) ** 2 + ((p[1] - cy) / ry) ** 2 < 1 for cx, cy, rx, ry in BEANS):
            pts.append(p)
    return np.array(pts)


dust_to = paw_targets()


def paw_scene(X, Y, t, progress, half_x, half_y):
    img = space_scene(X, Y, t, half_x, half_y) * 0.30

    # stardust flies in to form the paw
    e = float(smooth(0.0, 0.65, progress))
    pos = dust_from + (dust_to - dust_from) * e
    pos = pos + np.sin(t * 3 + dust_from * 9) * 0.04 * (1 - e)
    colour = np.tile(rgb(0.58, 0.28, 0.55), (N_DUST, 1))
    splat(img, pos[:, 0], pos[:, 1], np.full(N_DUST, 0.9), colour, half_x, half_y)

    # then it turns solid and glows
    d = np.full(X.shape, 9.0)
    for cx, cy, rx, ry in BEANS:
        d = np.minimum(d, np.hypot((X - cx) / rx, (Y - cy) / ry))
    solid = float(smooth(0.55, 0.85, progress))
    fill = (1 - smooth(0.85, 1.05, d)) * solid
    shade = rgb(0.62, 0.15, 0.42) * (1.05 - 0.45 * np.clip(d, 0, 1))[..., None]
    img = mix(img, shade, fill)
    halo = np.exp(-((d - 1.0) * 7.0) ** 2) * (d > 1) * solid * (0.35 + 0.15 * np.sin(t * 5))
    return np.clip(img + rgb(0.40, 0.10, 0.60) * halo[..., None], 0, 1)


# ---------- timeline ----------
LOOP = 18.0


def frame(t, X, Y, half_x, half_y):
    """Return an RGB image (ROWS, COLS, 3) for time t."""
    s = t % LOOP
    if s < 10.0:                                   # eye
        openness = float(smooth(0.2, 1.6, s))
        for blink in (3.0, 6.8):
            openness *= float(smooth(0.03, 0.22, abs(s - blink)))
        gx = float(np.interp(s, [0, 3.4, 4.0, 5.0, 5.8, 6.4, 10], [0, 0, -0.28, -0.28, 0.28, 0, 0]))
        gy = 0.03 * float(np.sin(s * 1.7))
        pupil = float(np.interp(s, [0, 2, 2.6, 7.2, 8.4, 10], [0.07, 0.07, 0.17, 0.12, 0.48, 0.75]))
        zoom = 1.0 + 11.0 * float(smooth(8.2, 10.0, s)) ** 2
        img = eye_scene(X, Y, t, openness, gx, gy, pupil, zoom)
        if s > 9.0:                                # dissolve into space
            a = float(smooth(9.0, 10.0, s))
            img = img * (1 - a) + space_scene(X, Y, t, half_x, half_y) * a
    elif s < 13.5:                                 # space
        img = space_scene(X, Y, t, half_x, half_y)
    else:                                          # paw, then fade out
        img = paw_scene(X, Y, t, (s - 13.5) / 3.5, half_x, half_y)
        img = img * (1 - float(smooth(17.2, 18.0, s)))
    return np.clip(img, 0, 1)


def to_text(img):
    """RGB image -> (character grid, colour index grid)."""
    lum = img.max(axis=2) * 0.6 + img.mean(axis=2) * 0.4
    chars = RAMP[(np.clip(lum, 0, 1) ** 0.85 * (len(RAMP) - 1)).astype(int)]
    # boost colour, since thin glyphs look darker than solid pixels
    q = np.round(np.clip(img ** 0.75, 0, 1) * (LEVELS - 1)).astype(int)
    idx = q[..., 0] * LEVELS * LEVELS + q[..., 1] * LEVELS + q[..., 2]
    return chars, idx


def palette_hex(i):
    step = 255 // (LEVELS - 1)
    r, g, b = i // (LEVELS * LEVELS), (i // LEVELS) % LEVELS, i % LEVELS
    return f"#{r * step:02x}{g * step:02x}{b * step:02x}"


def make_grid(cell_w, cell_h):
    """Coordinates for each cell, corrected for tall character shapes."""
    half_y = 1.05
    half_x = half_y * (COLS * cell_w) / (ROWS * cell_h)
    X, Y = np.meshgrid(np.linspace(-half_x, half_x, COLS, dtype=np.float32),
                       np.linspace(-half_y, half_y, ROWS, dtype=np.float32))
    return X, Y, half_x, half_y


# ---------- window ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Cat Eye -> Space -> Paw")
        root.configure(bg="black")

        family = "Consolas" if "Consolas" in tkfont.families() else "Courier"
        self.font = tkfont.Font(family=family, size=FONT_SIZE, weight="bold")
        cell_w, cell_h = self.font.measure("M"), self.font.metrics("linespace")
        self.w, self.h = cell_w * COLS, cell_h * ROWS
        self.grid = make_grid(cell_w, cell_h)

        self.canvas = tk.Canvas(root, width=self.w, height=self.h, bg="black",
                                highlightthickness=0)
        self.canvas.pack(expand=True)

        # one text layer per colour: far faster than one item per character
        self.layers, self.shown = {}, set()
        self.paused, self.clock, self.last = False, 0.0, time.perf_counter()

        root.bind("<Escape>", lambda e: root.destroy())
        root.bind("<space>", lambda e: setattr(self, "paused", not self.paused))
        root.bind("<F11>", lambda e: root.attributes(
            "-fullscreen", not root.attributes("-fullscreen")))
        self.tick()

    def layer(self, i):
        if i not in self.layers:
            self.layers[i] = self.canvas.create_text(
                0, 0, anchor="nw", font=self.font, fill=palette_hex(i), text="")
        return self.layers[i]

    def draw(self, chars, idx):
        used = set(np.unique(idx[chars != " "]).tolist())
        for i in used:
            masked = np.where(idx == i, chars, " ")
            text = "\n".join("".join(row) for row in masked.tolist())
            self.canvas.itemconfigure(self.layer(i), text=text)
        for i in self.shown - used:
            self.canvas.itemconfigure(self.layers[i], text="")
        self.shown = used

    def tick(self):
        start = time.perf_counter()
        if not self.paused:
            self.clock += start - self.last
            self.draw(*to_text(frame(self.clock, *self.grid)))
        self.last = start
        spent = (time.perf_counter() - start) * 1000
        self.root.after(max(1, int(1000 / FPS - spent)), self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()