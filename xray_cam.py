# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["mediapipe==0.10.21", "numpy<2", "pyvirtualcam", "moderngl", "sounddevice"]
# ///
"""X-ray cam: pinch your thumb and index finger, drag a window open in the air, and see the bones behind it.

    uv run xray_cam.py                 preview window
    uv run xray_cam.py --virtual       also send to a virtual camera (needs OBS)

Keys: 1-4 effect | T color | H tracking marks | X remove last | C clear | R record | M mute | Q quit
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np

TITLE = "X-ray cam"
MODES = ("X-ray", "Thermal", "Outline", "Pixel")
TINTS = ((1.0, .86, .62), (1.0, .74, .86), (.72, 1.0, .55), (.5, .78, 1.0))      # BGR: ice, violet, green, amber
MAX_WINDOWS, MIN_SIZE = 8, 36
PINCH, UNPINCH = .24, .38         # thumb-index gap, relative to hand size
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FACE_MARKS = (10, 33, 263, 1, 61, 291, 152, 234, 454)
WHITE = (255, 255, 255)


def smoothstep(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


# ---------- Bones: distance fields turned into meshes ----------
# Head units: x right, y up, z out of the face. The skull is symmetric, so only |x| is modelled.

def ellipsoid(p, c, r):
    q, r = p - np.array(c), np.array(r)
    k0 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1) / (np.linalg.norm(q / r ** 2, axis=-1) + 1e-9)


def capsule(p, a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1) - r


def join(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def carve(a, b, k):
    return -join(-a, b, k)


def cranium(p):
    p = np.concatenate([np.abs(p[..., :1]), p[..., 1:]], -1)
    d = ellipsoid(p, (0, .47, -.28), (.72, .74, .92))
    d = join(d, ellipsoid(p, (0, -.2, .3), (.36, .46, .34)), .22)            # upper jaw
    d = join(d, ellipsoid(p, (.47, -.14, .36), (.17, .13, .17)), .14)        # cheekbone
    d = join(d, capsule(p, (.56, -.13, .32), (.72, -.08, -.14), .045), .06)  # arch
    d = join(d, capsule(p, (.1, .23, .58), (.46, .2, .46), .06), .14)        # brow
    d = join(d, capsule(p, (0, .12, .62), (0, -.03, .72), .04), .1)          # nasal bridge
    d = carve(d, ellipsoid(p, (.78, .06, .32), (.16, .26, .26)), .1)         # temple
    d = carve(d, ellipsoid(p, (.285, .05, .66), (.2, .17, .42)), .03)        # eye socket
    return carve(d, ellipsoid(p, (.045, -.24, .7), (.085, .16, .34)), .025)  # nose


def mandible(p):
    p = np.concatenate([np.abs(p[..., :1]), p[..., 1:]], -1)
    d = capsule(p, (0, -.98, .5), (.24, -.96, .44), .1)
    for a, b, r in (((.24, -.94, .44), (.54, -.72, 0), .09), ((0, -.86, .5), (.26, -.84, .42), .07),
                    ((.26, -.84, .42), (.5, -.62, .04), .06), ((.54, -.7, 0), (.62, -.18, -.12), .065),
                    ((.55, -.6, .08), (.57, -.24, .1), .045)):
        d = join(d, capsule(p, a, b, r), .1)
    return d


def mesh_field(field, lo, hi, step):
    """Surface nets: one vertex per cell the surface crosses, one quad per crossed grid edge.
    Returns triangles as rows of position, normal, ridge."""
    lo = np.array(lo, float)
    grid = np.stack(np.meshgrid(*(np.arange(a, b + step, step) for a, b in zip(lo, hi)), indexing="ij"), -1)
    val = field(grid)
    cells = tuple(n - 1 for n in val.shape)
    corner = lambda c: val[tuple(slice(o, o + n) for o, n in zip(c, cells))]
    total, count = np.zeros((*cells, 3)), np.zeros(cells)
    for ax in range(3):
        for i in (0, 1):
            for j in (0, 1):
                a = np.insert([i, j], ax, 0)
                b = np.insert([i, j], ax, 1)
                va, vb = corner(a), corner(b)
                cross = (va < 0) != (vb < 0)
                t = np.where(cross, va / np.where(cross, va - vb, 1), 0)
                total += cross[..., None] * (a + (b - a) * t[..., None])
                count += cross
    used = count > 0
    at = np.full(cells, -1)
    at[used] = np.arange(used.sum())
    pos = lo + (np.argwhere(used) + total[used] / count[used][:, None]) * step
    e = np.eye(3)
    nor = np.stack([field(pos + e[i] * .006) - field(pos - e[i] * .006) for i in range(3)], -1)
    nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-9
    q = .03
    bend = (sum(field(pos + s * e[i] * q) for i in range(3) for s in (1, -1)) - 6 * field(pos)) / q ** 2
    ridge = np.clip((bend - 7) / 22, 0, .9)                    # sharp rims are dense bone, so they glow
    tri = []
    for ax in range(3):
        v, w = (ax + 1) % 3, (ax + 2) % 3
        inside = val[tuple(slice(0, n) for n in cells)] < 0
        cross = inside != (corner(e[ax].astype(int)) < 0)
        quad = np.stack([at, np.roll(at, 1, v), np.roll(at, 1, (v, w)), np.roll(at, 1, w)], -1)[cross]
        quad = quad[(quad >= 0).all(1)]
        tri += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    data = np.concatenate([pos, nor, ridge[:, None]], 1)
    return data[np.concatenate(tri).ravel()].astype(np.float32)


def lathe(profile, sides=18):
    """Spin a (radius, height) outline around the y axis."""
    p = np.array(profile, float)
    d = np.gradient(p, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = lambda r, y: np.stack([r[:, None] * np.cos(a), np.repeat(y[:, None], sides + 1, 1), r[:, None] * np.sin(a)], -1)
    data = np.concatenate([ring(p[:, 0], p[:, 1]), ring(n[:, 0], n[:, 1]), np.zeros((len(p), sides + 1, 1))], -1)
    a, b, c, d = data[:-1, :-1], data[1:, :-1], data[1:, 1:], data[:-1, 1:]
    return np.stack([a, b, c, a, c, d], 2).reshape(-1, 7).astype(np.float32)


SHAFT = ((0, 0), (.7, .015), (1.05, .06), (1, .12), (.68, .22), (.52, .42), (.52, .62), (.68, .8), (.95, .89), (.95, .95), (.6, .99), (0, 1))
TIP = ((0, 0), (.8, .02), (1.05, .08), (.9, .18), (.5, .42), (.42, .66), (.62, .8), (.66, .9), (.4, .98), (0, 1))
BALL = [(math.sin(a), -math.cos(a)) for a in np.linspace(0, math.pi, 15)]
CAPS = [(math.sin(a), -math.cos(a) + (.75 if a > math.pi / 2 else -.75)) for a in np.linspace(0, math.pi, 16)]
HINGE = np.array([0, -.16, -.12])


def matrix(x, y, z, origin):
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, origin
    return m


def along(a, b, r):
    """Place a unit-length bone from a to b with radius r."""
    d = b - a
    y = unit(d)
    x = unit(np.cross(y, (0, 0, 1) if abs(y[2]) < .9 else (1, 0, 0)))
    return matrix(x * r, d, np.cross(x, y) * r, a)


def teeth():
    """[(in the jaw?, matrix)] in head units."""
    out = []
    for jaw, y, rx, rz, size in ((False, -.6, .31, .36, 1), (True, -.75, .285, .34, .88)):
        for i in range(14):
            a, back = (i - 6.5) / 6.5 * 1.3, 1.25 if abs(i - 6.5) > 4 else 1
            c, s = math.cos(a), math.sin(a)
            out.append((jaw, matrix(np.array([c, 0, -s]) * .034 * size * back, np.array([0, .044 * size, 0]),
                                    np.array([s, 0, c]) * .03 * back, (s * rx, y, .2 + c * rz))))
    return out


BONE_V = """
#version 330
in vec3 pos, nor; in float ridge;
uniform mat4 model; uniform mat3 turn; uniform vec2 res;
out vec3 n; out float glow;
void main(){
    vec4 w = model*vec4(pos, 1); n = normalize(turn*nor); glow = ridge;
    gl_Position = vec4(w.x/res.x*2. - 1., 1. - w.y/res.y*2., 0, 1);
}"""

BONE_F = """
#version 330
in vec3 n; in float glow; out vec4 col;
uniform vec3 tint, look;            // look: gain, base, power
void main(){
    float facing = normalize(n).z, edge = pow(1. - min(abs(facing), 1.), look.z) + glow;
    edge *= facing < 0. ? .3 : 1.;  // the far side stays faint
    col = vec4(mix(tint, vec3(1), min(edge*.6, 1.))*(look.y + edge)*look.x, 1);
}"""


class Bones:
    """Draws the skull and hands as glowing film, in camera pixels."""
    LOOK = {"skull": (.62, .13, 2), "inner": (.2, .05, 3), "tooth": (.5, .25, 1.6), "bone": (.55, .16, 1.5)}

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.ctx = ctx = moderngl.create_standalone_context(require=330)
        self.prog = ctx.program(vertex_shader=BONE_V, fragment_shader=BONE_F)
        self.prog["res"] = (w, h)
        self.msaa = ctx.framebuffer([ctx.renderbuffer((w, h), 4, samples=4)])
        self.out = ctx.framebuffer([ctx.texture((w, h), 4)])
        meshes = {"cranium": mesh_field(cranium, (-.95, -.85, -1.35), (.95, 1.4, .95), .032),
                  "jaw": mesh_field(mandible, (-.85, -1.2, -.35), (.85, 0, .75), .028),
                  "shaft": lathe(SHAFT), "tip": lathe(TIP), "ball": lathe(BALL), "tooth": lathe(CAPS, 10)}
        self.mesh = {k: ctx.vertex_array(self.prog, [(ctx.buffer(m.tobytes()), "3f 3f 1f", "pos", "nor", "ridge")])
                     for k, m in meshes.items()}
        self.teeth = teeth()

    def world(self, lm):
        """Landmarks (0..1, y down) to pixels with y up and z toward the camera."""
        return np.stack([lm[:, 0] * self.w, self.h - lm[:, 1] * self.h, -lm[:, 2] * self.w], 1)

    def pose_head(self, lm):
        """Returns (head matrix, jaw angle, readings)."""
        p = self.world(lm)
        x, rise = p[454] - p[234], p[10] - p[2]
        sx, sy = np.linalg.norm(x) / 1.5, np.linalg.norm(rise) / 1.12
        x = unit(x)
        up = unit(rise - x * (rise @ x))
        y = unit(up * .989 + np.cross(x, up) * .15)            # the forehead sits behind the lip
        z = np.cross(x, y)
        eyes = p[[33, 133, 362, 263]].mean(0)
        head = matrix(x * sx, y * sy, z * sx, eyes - y * .05 * sy - z * .5 * sx)
        jaw = float(np.clip((np.linalg.norm(p[13] - p[14]) / sy - .02) / .8, 0, .6))
        deg = math.degrees
        return head, jaw, {"YAW": f"{deg(math.atan2(z[0], z[2])):+05.1f}", "PITCH": f"{deg(math.asin(np.clip(z[1], -1, 1))):+05.1f}",
                           "ROLL": f"{deg(math.atan2(x[1], x[0])):+05.1f}", "JAW": f"{jaw / .6:.0%}",
                           "RANGE": f"{14 * .9 * self.w / (sx * 1.5):.0f} CM"}

    def head_parts(self, head, jaw):
        c, s = math.cos(jaw), math.sin(jaw)
        swing = matrix((1, 0, 0), (0, c, s), (0, -s, c), HINGE) @ matrix(*np.eye(3), -HINGE)
        yield "cranium", "skull", head
        yield "ball", "inner", head @ matrix((.66, 0, 0), (0, .68, 0), (0, 0, .85), (0, .47, -.28))
        yield "jaw", "skull", head @ swing
        for lower, m in self.teeth:
            yield "tooth", "tooth", head @ (swing @ m if lower else m)

    def hand_parts(self, lm):
        p = self.world(lm)
        size, mix = np.linalg.norm(p[0] - p[9]), lambda a, b, t: a + (b - a) * t
        for f, finger in enumerate(FINGERS):
            chain = [p[i] for i in finger]
            if f:
                chain.insert(0, mix(p[0], p[finger[0]], .3))   # palm bone; the thumb has one bone fewer
            radii = (.062, .054, .045, .04)[-(len(chain) - 1):]
            for i, r in enumerate(radii):
                last = i == len(radii) - 1
                yield ("tip" if last else "shaft"), "bone", along(mix(chain[i], chain[i + 1], .04),
                                                                  mix(chain[i], chain[i + 1], .86 if last else .96), r * size)
        across, back = unit(p[17] - p[5]), unit(p[0] - p[9])
        for i in range(8):                                     # wrist bones, two rows of four
            row, col = divmod(i, 4)
            c = p[0] + across * (col - 1.5) / 1.5 * size * (.15 if row else .18) - back * size * (.06 if row else .19)
            yield "ball", "bone", matrix(*(np.diag((.068, .075, .06)) * size), c)
        for off, r in ((-.1, .12), (.13, .08)):                # forearm
            a = p[0] + (across * off + back * .08) * size
            yield "shaft", "bone", along(a, a + back * size * 1.5, r * size)

    def render(self, parts, tint):
        """parts: (mesh, look, matrix). Returns a black BGR image with glowing bones."""
        with self.ctx as ctx:
            self.msaa.use()
            ctx.clear(0, 0, 0, 0)
            ctx.enable_only(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.prog["tint"] = tint
            for mesh, look, m in parts:
                try:
                    turn = np.linalg.inv(m[:3, :3]).T
                except np.linalg.LinAlgError:                  # a bone seen exactly end-on
                    continue
                self.prog["look"] = self.LOOK[look]
                self.prog["model"].write(m.T.astype(np.float32).tobytes())
                self.prog["turn"].write((turn / (np.abs(turn).max() + 1e-12)).T.astype(np.float32).tobytes())
                self.mesh[mesh].render(moderngl.TRIANGLES)
            ctx.copy_framebuffer(self.out, self.msaa)
            raw = self.out.read(components=3, alignment=1)
        return np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)


# ---------- Tracking and windows ----------

class Tracker:
    def __init__(self):
        import mediapipe as mp
        s = mp.solutions
        self.hands = s.hands.Hands(max_num_hands=2, model_complexity=1,
                                   min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.face = s.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False)

    def find(self, rgb):
        """(face or None, [hands]); each is an (n, 3) array in 0..1."""
        points = lambda r: np.array([(p.x, p.y, p.z) for p in r.landmark])
        faces = self.face.process(rgb).multi_face_landmarks
        hands = self.hands.process(rgb).multi_hand_landmarks
        return points(faces[0]) if faces else None, [points(h) for h in hands or []]


def follow(old, new):
    """Steady when still, quick when moving."""
    if old is None:
        return new
    return old + (new - old) * min(1, .35 + 25 * np.linalg.norm(new[0, :2] - old[0, :2]))


class Window:
    def __init__(self, x, y):
        self.a, self.b = np.array([x, y], float), np.array([x, y], float)

    @property
    def rect(self):
        (x0, y0), (x1, y1) = np.minimum(self.a, self.b), np.maximum(self.a, self.b)
        return int(x0), int(y0), int(x1), int(y1)


class Hand:
    def __init__(self, lm):
        self.lm, self.grab, self.missed, self.point = lm, None, 0, None


class Scene:
    """The open windows, and who is dragging what. Everything is in camera pixels."""

    def __init__(self, w, h, sound=None):
        self.w, self.h, self.sound = w, h, sound
        self.windows, self.active, self.hands, self.face = [], None, [], None

    def hit(self, x, y):
        for win in reversed(self.windows):
            x0, y0, x1, y1 = win.rect
            if x0 < x < x1 and y0 < y < y1:
                return win

    def grab(self, x, y):
        """Returns [window, last point or None when drawing a new one]."""
        win = self.hit(x, y)
        if win:
            self.active = win
            return [win, np.array([x, y], float)]
        self.active = win = Window(x, y)
        self.windows = (self.windows + [win])[-MAX_WINDOWS:]
        return [win, None]

    def drag(self, grab, x, y):
        win, last = grab
        now = np.array([x, y], float)
        if last is None:
            win.b = now
        else:
            win.a, win.b, grab[1] = win.a + now - last, win.b + now - last, now

    def release(self, grab):
        win, last = grab
        if win in self.windows and min(abs(win.b - win.a)) < MIN_SIZE:
            self.remove(win)
        elif last is None and self.sound:
            self.sound.play("open")

    def remove(self, win):
        if win in self.windows:
            self.windows.remove(win)
        if self.active is win:
            self.active = self.windows[-1] if self.windows else None

    def clear(self):
        self.windows, self.active = [], None
        for hand in self.hands:
            hand.grab = None

    def track(self, face, hands):
        self.face = None if face is None else follow(self.face, face)
        free, kept = list(self.hands), []
        for lm in hands:
            far = lambda h: np.linalg.norm(h.lm[0, :2] - lm[0, :2])
            near = min(free, key=far, default=None)
            if near and far(near) < .25:
                free.remove(near)
                near.lm, near.missed = follow(near.lm, lm), 0
            else:
                near = Hand(lm)
            kept.append(near)
        for hand in free:                                      # ride out short dropouts mid-drag
            hand.missed += 1
            if hand.missed < 6 and len(kept) < 2:
                kept.append(hand)
            elif hand.grab:
                self.release(hand.grab)
        self.hands = kept
        for hand in kept:
            if not hand.missed:
                self.pinch(hand)

    def pinch(self, hand):
        p = hand.lm[:, :2] * (self.w, self.h)
        size = max(np.linalg.norm(p[0] - p[9]), np.linalg.norm(p[5] - p[17]) * 1.3) + 1e-6
        gap = np.linalg.norm(p[4] - p[8]) / size
        hand.point = x, y = (p[4] + p[8]) / 2
        if not hand.grab and gap < PINCH:
            hand.grab = self.grab(x, y)
        elif hand.grab and gap > UNPINCH:
            self.release(hand.grab)
            hand.grab = None
        if hand.grab:
            self.drag(hand.grab, x, y)


# ---------- Drawing ----------

HEAT = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_INFERNO).reshape(256, 3)


def lens(roi, mode, tint, bones):
    """What a window shows, given the video behind it."""
    h, w = roi.shape[:2]
    if mode == "X-ray":
        dark = roi * .5 + np.array(tint, np.float32) * 26
        return (255 - (255 - dark) * (255 - bones.astype(np.float32)) / 255).astype(np.uint8)
    if mode == "Pixel":
        small = cv2.resize(roi, (max(1, w // 18), max(1, h // 18)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    if mode == "Thermal":
        return HEAT[gray]
    edge = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return (np.clip((edge - 12) * 4, 0, 247)[..., None] * np.array(tint, np.float32) + 8).astype(np.uint8)


def text(img, s, x, y, size, color=WHITE, right=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if right:
        x -= cv2.getTextSize(s, font, size, 1)[0][0]
    cv2.putText(img, s, (int(x), int(y)), font, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), font, size, color, 1, cv2.LINE_AA)


def frame_window(img, rect, u):
    x0, y0, x1, y1 = rect
    cv2.rectangle(img, (x0, y0), (x1, y1), (190, 190, 190), 1)
    step = max(6, int(12 * u))
    for i, x in enumerate(range(x0 + step, x1, step), 1):
        k = int((4 if i % 5 else 8) * u)
        cv2.line(img, (x, y0), (x, y0 + k), (200, 200, 200), 1)
        cv2.line(img, (x, y1), (x, y1 - k), (200, 200, 200), 1)
    for i, y in enumerate(range(y0 + step, y1, step), 1):
        k = int((4 if i % 5 else 8) * u)
        cv2.line(img, (x0, y), (x0 + k, y), (200, 200, 200), 1)
        cv2.line(img, (x1, y), (x1 - k, y), (200, 200, 200), 1)
    o, k = int(4 * u), int(min(18 * u, (x1 - x0) / 3, (y1 - y0) / 3))
    for x, y, sx, sy in ((x0 - o, y0 - o, 1, 1), (x1 + o, y0 - o, -1, 1), (x0 - o, y1 + o, 1, -1), (x1 + o, y1 + o, -1, -1)):
        cv2.polylines(img, [np.array([(x + k * sx, y), (x, y), (x, y + k * sy)])], False, WHITE, max(2, int(2.5 * u)), cv2.LINE_AA)


def draw_marks(img, scene, readings, flip, now):
    """Tracking marks and numbers. flip: the image is mirrored, but text must still read normally."""
    h, w = img.shape[:2]
    u = h / 720
    at = lambda p: (int(w - p[0] if flip else p[0]), int(p[1]))
    if scene.face is not None:
        p = [at(q) for q in scene.face[:, :2] * (w, h)]
        for a, b in ((33, 263), (61, 291), (10, 1), (1, 152)):
            cv2.line(img, p[a], p[b], (190, 190, 190), 1, cv2.LINE_AA)
        k = max(2, int(4 * u))
        for i in FACE_MARKS:
            cv2.rectangle(img, (p[i][0] - k, p[i][1] - k), (p[i][0] + k, p[i][1] + k), WHITE, 1)
    for hand in scene.hands:
        if hand.point is not None:
            cv2.circle(img, at(hand.point), int((7 if hand.grab else 12) * u), WHITE, 1, cv2.LINE_AA)
            if hand.grab:
                cv2.circle(img, at(hand.point), max(2, int(2.5 * u)), WHITE, -1, cv2.LINE_AA)
    if not scene.active:
        return
    x0, y0, x1, y1 = scene.active.rect
    if flip:
        x0, x1 = w - x1, w - x0
    wide = int(118 * u)
    x = x1 + int(16 * u)
    if x + wide > w:
        x = max(8, x0 - int(16 * u) - wide)
    y = max(16, y0 + int(6 * u))
    i = np.arange(41)
    wave = np.stack([x + wide * i / 40, y + np.sin(i * .9 + now * 6) * np.sin(i * .23 + now * 2) * 4 * u], 1)
    cv2.polylines(img, [wave.astype(np.int32)], False, WHITE, 1, cv2.LINE_AA)
    for i, (k, v) in enumerate({**(readings or {"FACE": "NONE"}), "SIZE": f"{x1 - x0}x{y1 - y0}"}.items()):
        text(img, k, x, y + (24 + i * 16) * u, .4 * u)
        text(img, v, x + wide, y + (24 + i * 16) * u, .4 * u, right=True)


class Bar:
    """Clickable effect buttons along the bottom of the preview."""

    def __init__(self, w, h):
        self.u = h / 720
        self.wide, self.tall = int(96 * self.u), int(34 * self.u)
        self.x, self.y = (w - self.wide * len(MODES)) // 2, h - self.tall - int(18 * self.u)

    def hit(self, x, y):
        i = (x - self.x) // self.wide
        return MODES[i] if self.y <= y <= self.y + self.tall and 0 <= i < len(MODES) else None

    def draw(self, img, mode):
        x1, y1 = self.x + self.wide * len(MODES), self.y + self.tall
        box = img[self.y:y1, self.x:x1]
        box[:] = (box * .3).astype(np.uint8)
        for i, name in enumerate(MODES):
            x, size = self.x + i * self.wide, .48 * self.u
            if name == mode:
                cv2.rectangle(img, (x + 2, self.y + 2), (x + self.wide - 3, y1 - 3), (85, 80, 76), -1)
            tw, th = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0]
            cv2.putText(img, name, (x + (self.wide - tw) // 2, self.y + (self.tall + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        size, WHITE if name == mode else (175, 170, 165), 1, cv2.LINE_AA)


class Sound:
    """Synthesised, so there are no audio files to ship."""
    RATE = 44100

    def __init__(self, muted=False):
        self.muted = muted
        t = np.arange(int(.32 * self.RATE)) / self.RATE
        hum = np.sin(2 * np.pi * 120 * t) * .5 + np.sin(2 * np.pi * 240 * t) * .25
        ping = np.sin(2 * np.pi * (1500 + 500 * smoothstep(0, .06, t)) * t) * np.exp(-t * 26)
        fade = np.minimum(1, t / .004) * (1 - smoothstep(.18, .32, t))
        clips = {"open": (hum * .35 + ping * .3) * fade, "switch": ping * fade * .25}
        self.clips = {k: v.astype(np.float32) for k, v in clips.items()}

    def play(self, name):
        if self.muted:
            return
        try:
            import sounddevice as sd
            sd.play(self.clips[name], self.RATE)
        except Exception as e:
            print("Sound is off:", e)
            self.muted = True


class Recorder:
    """Saves what the preview shows, without the buttons, at a steady 30 fps."""

    def __init__(self, w, h):
        self.path = Path(__file__).resolve().parent / time.strftime("xray %Y-%m-%d %H.%M.%S.mp4")
        self.out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        self.start, self.count = time.monotonic(), 0

    def write(self, img):
        due = int((time.monotonic() - self.start) * 30) + 1
        for _ in range(due - self.count):                      # repeat frames if the camera is slower
            self.out.write(img)
        self.count = max(self.count, due)

    def stop(self):
        self.out.release()
        print("Saved", self.path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--virtual", action="store_true", help="send to OBS Virtual Camera")
    ap.add_argument("--mute", action="store_true", help="no sound")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Can't read the camera. On Mac, allow your terminal app in System Settings > "
                         "Privacy & Security > Camera, then restart it. Or try --camera 1.")
    h, w = frame.shape[:2]

    vcam = None
    if args.virtual:
        import pyvirtualcam
        try:
            vcam = pyvirtualcam.Camera(w, h, 30, fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as e:
            raise SystemExit(f"No virtual camera: {e}\nInstall OBS, start and stop its "
                             "virtual camera once, then try again.")
        print("Virtual camera:", vcam.device)

    sound, bar, flip = Sound(args.mute), Bar(w, h), not args.no_mirror
    tracker, bones, scene = Tracker(), Bones(w, h), Scene(w, h, sound)
    mode, tint, marks, mouse, rec = MODES[0], 0, True, None, None

    def on_mouse(event, x, y, flags, _):
        nonlocal mode, mouse
        cx = w - x if flip else x
        if event == cv2.EVENT_LBUTTONDOWN:
            picked = bar.hit(x, y)
            if picked:
                mode = picked
                sound.play("switch")
            else:
                mouse = scene.grab(cx, y)
        elif event == cv2.EVENT_MOUSEMOVE and mouse:
            scene.drag(mouse, cx, y)
        elif event == cv2.EVENT_LBUTTONUP and mouse:
            scene.release(mouse)
            mouse = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            scene.remove(scene.hit(cx, y))

    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    cv2.imshow(TITLE, frame)
    cv2.resizeWindow(TITLE, 960, 960 * h // w)
    cv2.moveWindow(TITLE, 160, 80)
    cv2.setWindowProperty(TITLE, cv2.WND_PROP_TOPMOST, 1)      # stay above other windows
    cv2.setMouseCallback(TITLE, on_mouse)
    print("Pinch your thumb and index finger, drag, and let go to open a window. Press Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped.")
                break
            now = time.monotonic()
            key = chr(cv2.waitKey(1) & 0xFF).lower()
            if key in "q\x1b":
                break
            if key in "1234":
                mode = MODES[int(key) - 1]
                sound.play("switch")
            elif key == "t":
                tint = (tint + 1) % len(TINTS)
            elif key == "h":
                marks = not marks
            elif key == "x" and scene.windows:
                scene.remove(scene.windows[-1])
            elif key == "c":
                scene.clear()
                mouse = None
            elif key == "m":
                sound.muted = not sound.muted
                print("Muted" if sound.muted else "Sound on")
            elif key == "r":
                if rec:
                    rec.stop()
                rec = None if rec else Recorder(w, h)

            scene.track(*tracker.find(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            out, film, readings = frame.copy(), None, None
            if scene.face is not None:
                head, jaw, readings = bones.pose_head(scene.face)
            if mode == "X-ray" and scene.windows:
                parts = list(bones.head_parts(head, jaw)) if scene.face is not None else []
                for hand in scene.hands:
                    parts += bones.hand_parts(hand.lm)
                film = bones.render(parts, TINTS[tint])
            for win in scene.windows:
                x0, y0, x1, y1 = win.rect
                cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
                if cx1 - cx0 > 1 and cy1 - cy0 > 1:
                    area = slice(cy0, cy1), slice(cx0, cx1)
                    out[area] = lens(out[area], mode, TINTS[tint], None if film is None else film[area])
                    frame_window(out, win.rect, h / 720)

            view = cv2.flip(out, 1) if flip else out.copy()
            if marks:
                draw_marks(view, scene, readings, flip, now)
            if vcam:                                           # calls see you unmirrored, so text is drawn again
                if marks:
                    draw_marks(out, scene, readings, False, now)
                vcam.send(out)
            if rec:
                rec.write(view)
                cv2.circle(view, (w - 30, 30), 9, (40, 40, 230), -1, cv2.LINE_AA)
            if not scene.windows:
                text(view, "Pinch and drag to open a window", 30, 50, .9 * h / 720)
            bar.draw(view, mode)
            cv2.imshow(TITLE, view)
    finally:
        if rec:
            rec.stop()
        cap.release()
        if vcam:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
