import cv2
import mediapipe as mp
import time
import math
import os
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

WIN = "RETROLENS"

# BGR
CYAN = (220, 210, 40)
CYAN_SOFT = (200, 180, 60)
MAGENTA = (200, 70, 255)
WHITE = (246, 246, 250)
MUTED = (190, 188, 186)
DARK = (18, 16, 22)
PILL = (36, 32, 40)
RED = (70, 70, 230)

FILTERS = [
    ("MONO", "Mono"),
    ("DUAL-TONE", "Dual"),
    ("PIXELATE", "Pixel"),
    ("INVERT", "Invert"),
    ("SEPIA", "Sepia"),
    ("BLUR", "Blur"),
    ("THERMAL", "Thermal"),
    ("SKETCH", "Sketch"),
    ("GLITCH", "Glitch"),
    ("NEON", "Neon"),
    ("GALAXY", "Galaxy"),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _font_path(bold=False):
    names = (
        ["segoeuib.ttf", "seguisb.ttf", "arialbd.ttf", "calibrib.ttf"]
        if bold
        else ["segoeui.ttf", "segoeuil.ttf", "arial.ttf", "calibri.ttf", "bahnschrift.ttf"]
    )
    roots = [
        r"C:\Windows\Fonts",
        "/System/Library/Fonts/Supplemental",
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype/liberation",
    ]
    extras = [
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for root in roots:
        for name in names:
            path = os.path.join(root, name)
            if os.path.isfile(path):
                return path
    for path in extras:
        if os.path.isfile(path):
            return path
    return None


class Type:
    def __init__(self):
        self.ok = HAS_PIL
        self._fonts = {}
        self._glyphs = {}

    def font(self, size, bold=False):
        key = (int(size), bold)
        if key in self._fonts:
            return self._fonts[key]
        path = _font_path(bold)
        try:
            font = ImageFont.truetype(path, int(size)) if path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
            self.ok = False
        self._fonts[key] = font
        return font

    def measure(self, text, size=16, bold=False):
        if not self.ok:
            return (int(len(text) * size * 0.55), int(size * 1.2))
        font = self.font(size, bold)
        dummy = Image.new("L", (1, 1))
        draw = ImageDraw.Draw(dummy)
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
        return x1 - x0, y1 - y0

    def draw(self, img, text, xy, size=16, color=WHITE, bold=False, align="left", shadow=True):
        x, y = int(xy[0]), int(xy[1])
        if not self.ok:
            (tw, th) = self.measure(text, size, bold)
            if align == "center":
                x -= tw // 2
            elif align == "right":
                x -= tw
            scale = max(0.4, size / 22.0)
            if shadow:
                cv2.putText(img, text, (x + 1, y + th - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, text, (x, y + th - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            return

        cache_key = (text, int(size), bold, color)
        glyph = self._glyphs.get(cache_key)
        if glyph is None:
            font = self.font(size, bold)
            dummy = Image.new("RGBA", (1, 1))
            draw = ImageDraw.Draw(dummy)
            x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
            pad = 3
            w, h = (x1 - x0) + pad * 2, (y1 - y0) + pad * 2
            canvas = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            fill = (int(color[2]), int(color[1]), int(color[0]), 255)
            if shadow:
                draw.text((pad - x0 + 1, pad - y0 + 1), text, font=font, fill=(0, 0, 0, 140))
            draw.text((pad - x0, pad - y0), text, font=font, fill=fill)
            arr = np.array(canvas)
            bgr = arr[:, :, 2::-1]
            alpha = arr[:, :, 3]
            glyph = (bgr, alpha)
            if len(self._glyphs) > 256:
                self._glyphs.clear()
            self._glyphs[cache_key] = glyph

        bgr, alpha = glyph
        gh, gw = alpha.shape
        if align == "center":
            x -= gw // 2
        elif align == "right":
            x -= gw
        blit_alpha(img, bgr, alpha, x, y)


typeface = Type()


def blit_alpha(img, bgr, alpha, x, y):
    h, w = img.shape[:2]
    gh, gw = alpha.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + gw), min(h, y + gh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    roi = img[y0:y1, x0:x1]
    a = (alpha[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32) / 255.0)[:, :, None]
    src = bgr[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    roi[:] = (src * a + roi.astype(np.float32) * (1.0 - a)).astype(np.uint8)


def rounded_mask(rw, rh, radius):
    mask = np.zeros((rh, rw), np.uint8)
    r = int(max(1, min(radius, rw // 2, rh // 2)))
    cv2.rectangle(mask, (r, 0), (rw - r, rh), 255, -1)
    cv2.rectangle(mask, (0, r), (rw, rh - r), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1)
    cv2.circle(mask, (rw - r - 1, r), r, 255, -1)
    cv2.circle(mask, (r, rh - r - 1), r, 255, -1)
    cv2.circle(mask, (rw - r - 1, rh - r - 1), r, 255, -1)
    return mask


def fill_round_rect(img, x1, y1, x2, y2, color, alpha=0.45, radius=14, border=None):
    h, w = img.shape[:2]
    x1, y1 = int(max(0, x1)), int(max(0, y1))
    x2, y2 = int(min(w, x2)), int(min(h, y2))
    rw, rh = x2 - x1, y2 - y1
    if rw <= 1 or rh <= 1:
        return
    mask = rounded_mask(rw, rh, radius)
    roi = img[y1:y2, x1:x2]
    m = (mask.astype(np.float32) / 255.0) * alpha
    color_arr = np.array(color, dtype=np.float32)
    roi[:] = (roi.astype(np.float32) * (1.0 - m[:, :, None]) + color_arr * m[:, :, None]).astype(np.uint8)
    if border is not None:
        overlay = roi.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, border, 1, cv2.LINE_AA)
        roi[:] = cv2.addWeighted(overlay, 0.85, roi, 0.15, 0)


def make_galaxy(w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = 36
    bg[:, :, 1] = 8
    bg[:, :, 2] = 16
    blobs = [
        (0.28, 0.42, 0.38, (90, 18, 110)),
        (0.72, 0.58, 0.42, (48, 70, 150)),
        (0.52, 0.22, 0.28, (110, 28, 36)),
        (0.18, 0.78, 0.30, (70, 40, 20)),
    ]
    for cx_n, cy_n, sigma_n, color in blobs:
        cx, cy = cx_n * w, cy_n * h
        sigma = sigma_n * min(w, h)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
        for i in range(3):
            bg[:, :, i] += g * color[i]
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(7)
    n = max(400, (w * h) // 1800)
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    for x, y in zip(xs, ys):
        bg[y, x] = (255, 245, 240)
    for _ in range(80):
        sx = int(rng.integers(0, w))
        sy = int(rng.integers(0, h))
        r = int(rng.integers(2, 5))
        col = (int(rng.integers(160, 255)), int(rng.integers(90, 200)), 255)
        cv2.circle(bg, (sx, sy), r, col, -1, cv2.LINE_AA)
    return bg


def make_vignette(h, w):
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist = np.sqrt(((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2)
    vig = 1.0 - np.clip((dist - 0.55) * 0.85, 0, 0.42)
    return vig.astype(np.float32)[:, :, None]


def apply_filter(roi, filter_name, x=0, y=0, mask_person=None, frame_galaxy=None):
    if filter_name == "MONO":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=1.15, beta=-8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if filter_name == "INVERT":
        return cv2.bitwise_not(roi)
    if filter_name == "BLUR":
        return cv2.GaussianBlur(roi, (31, 31), 0)
    if filter_name == "SEPIA":
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        filtered = cv2.transform(roi, kernel)
        return np.clip(filtered, 0, 255).astype(np.uint8)
    if filter_name == "DUAL-TONE":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mask_c = cv2.threshold(gray, 118, 255, cv2.THRESH_BINARY)
        filtered = np.zeros_like(roi)
        filtered[mask_c == 255] = (70, 170, 255)
        filtered[mask_c == 0] = (160, 40, 90)
        return filtered
    if filter_name == "PIXELATE":
        h_r, w_r = roi.shape[:2]
        step = max(8, min(w_r, h_r) // 18)
        if h_r > step and w_r > step:
            small = cv2.resize(roi, (max(1, w_r // step), max(1, h_r // step)), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(small, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
        return roi
    if filter_name == "THERMAL":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    if filter_name == "SKETCH":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
    if filter_name == "GLITCH":
        h_r, w_r = roi.shape[:2]
        glitch_roi = roi.copy()
        shift = max(5, w_r // 22)
        if w_r > shift:
            glitch_roi[:, :-shift, 2] = roi[:, shift:, 2]
            glitch_roi[:, shift:, 0] = roi[:, :-shift, 0]
        tick = int(time.time() * 14)
        for i in range(4):
            y0 = (tick * 41 + i * 89) % max(1, h_r)
            sl = max(2, h_r // 20)
            y1 = min(h_r, y0 + sl)
            dx = ((tick * 17 + i * 31) % 23) - 11
            glitch_roi[y0:y1] = np.roll(glitch_roi[y0:y1], dx, axis=1)
        return glitch_roi
    if filter_name == "NEON":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 48, 140)
        neon = np.zeros_like(roi)
        neon[edges > 0] = (255, 230, 70)
        glow = cv2.GaussianBlur(neon, (21, 21), 0)
        dark = (roi.astype(np.float32) * 0.12).astype(np.uint8)
        mixed = cv2.add(dark, glow)
        mixed = cv2.add(mixed, neon)
        return mixed
    if filter_name == "GALAXY" and mask_person is not None and frame_galaxy is not None:
        bh, bw = roi.shape[:2]
        roi_mask = mask_person[y:y + bh, x:x + bw]
        roi_galaxy = frame_galaxy[y:y + bh, x:x + bw]
        if roi_mask.shape[:2] != (bh, bw) or roi_galaxy.shape[:2] != (bh, bw):
            return roi
        filtered = roi.copy()
        filtered[roi_mask == 0] = roi_galaxy[roi_mask == 0]
        return filtered
    return roi


def order_portal(pts):
    pts = [list(p) for p in pts]
    pts.sort(key=lambda p: p[1])
    top = sorted(pts[:2], key=lambda p: p[0])
    bot = sorted(pts[2:], key=lambda p: p[0])
    return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)


def glow_polygon(img, poly, color, t):
    pad = 28
    x, y, bw, bh = cv2.boundingRect(poly.astype(np.int32))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + bw + pad), min(img.shape[0], y + bh + pad)
    roi = img[y0:y1, x0:x1]
    local = (poly - [x0, y0]).astype(np.int32)
    overlay = roi.copy()
    cv2.polylines(overlay, [local], True, color, 12, cv2.LINE_AA)
    cv2.polylines(overlay, [local], True, color, 6, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.32, roi, 0.68, 0, roi)
    cv2.polylines(roi, [local], True, WHITE, 2, cv2.LINE_AA)

    pts = poly.reshape(-1, 2)
    n = len(pts)
    lengths = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        lengths.append(float(np.linalg.norm(b - a)))
    total = sum(lengths) or 1.0
    n_orbs = 10
    for k in range(n_orbs):
        dist = ((t * 0.28 + k / n_orbs) % 1.0) * total
        acc = 0.0
        pos = pts[0]
        for i, seg in enumerate(lengths):
            if acc + seg >= dist:
                u = 0 if seg == 0 else (dist - acc) / seg
                pos = pts[i] * (1 - u) + pts[(i + 1) % n] * u
                break
            acc += seg
        px, py = int(pos[0]), int(pos[1])
        cv2.circle(img, (px, py), 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), 2, WHITE, -1, cv2.LINE_AA)

    for i in range(n):
        p = pts[i].astype(int)
        nxt = pts[(i + 1) % n]
        prv = pts[(i - 1) % n]
        d1 = nxt - pts[i]
        d2 = prv - pts[i]
        n1 = d1 / (np.linalg.norm(d1) + 1e-6)
        n2 = d2 / (np.linalg.norm(d2) + 1e-6)
        L = 14
        a = (pts[i] + n1 * L).astype(int)
        b = (pts[i] + n2 * L).astype(int)
        cv2.line(img, tuple(p), tuple(a), WHITE, 2, cv2.LINE_AA)
        cv2.line(img, tuple(p), tuple(b), WHITE, 2, cv2.LINE_AA)


class Particles:
    def __init__(self, cap=70):
        self.items = []
        self.cap = cap

    def emit(self, poly, n=5):
        pts = poly.reshape(-1, 2)
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            for _ in range(n):
                u = np.random.random()
                p = a * u + b * (1 - u)
                nx, ny = (b - a)
                mag = math.hypot(nx, ny) + 1e-6
                ox, oy = -ny / mag, nx / mag
                side = 1 if np.random.random() > 0.5 else -1
                self.items.append([
                    float(p[0] + np.random.uniform(-6, 6)),
                    float(p[1] + np.random.uniform(-6, 6)),
                    ox * side * np.random.uniform(18, 50),
                    oy * side * np.random.uniform(18, 50),
                    np.random.uniform(0.35, 0.85),
                    np.random.uniform(1.4, 3.2),
                ])
        if len(self.items) > self.cap:
            self.items = self.items[-self.cap:]

    def update(self, img, dt):
        live = []
        for x, y, vx, vy, life, size in self.items:
            x += vx * dt
            y += vy * dt
            life -= dt
            if life <= 0:
                continue
            r = max(1, int(size * (life / 0.7)))
            cv2.circle(img, (int(x), int(y)), r + 2, CYAN_SOFT, -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), r, WHITE, -1, cv2.LINE_AA)
            live.append([x, y, vx, vy, life, size])
        self.items = live


def draw_viewfinder(img, x, y, bw, bh, color, t):
    pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 2.2))
    col = tuple(int(c * pulse + 255 * (1 - pulse) * 0.35) for c in color)
    L = max(18, int(min(bw, bh) * 0.08))
    thick = 2
    corners = [
        ((x, y), (1, 0), (0, 1)),
        ((x + bw, y), (-1, 0), (0, 1)),
        ((x, y + bh), (1, 0), (0, -1)),
        ((x + bw, y + bh), (-1, 0), (0, -1)),
    ]
    for (cx, cy), dx, dy in corners:
        cv2.line(img, (cx, cy), (cx + dx[0] * L, cy + dx[1] * L), col, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx + dy[0] * L, cy + dy[1] * L), col, thick, cv2.LINE_AA)


def draw_hands(img, hands, pulse):
    h, w = img.shape[:2]
    for lms in hands:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], (90, 80, 70), 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            r = 3 if i in (4, 8, 12, 16, 20) else 2
            cv2.circle(img, p, r, MUTED, -1, cv2.LINE_AA)
        r = 6 + int(2 * pulse)
        for i in (4, 8):
            cv2.circle(img, pts[i], r + 4, CYAN, 1, cv2.LINE_AA)
            cv2.circle(img, pts[i], r, CYAN, -1, cv2.LINE_AA)
            cv2.circle(img, pts[i], 2, WHITE, -1, cv2.LINE_AA)


def draw_hud(img, current, fps, n_hands, t, switch_t, scale, show_hint):
    h, w = img.shape[:2]
    top_h = int(54 * scale)
    bot_h = int(92 * scale)
    fill_round_rect(img, 0, 0, w, top_h, DARK, 0.55, 0)
    fill_round_rect(img, 0, h - bot_h, w, h, DARK, 0.58, 0)
    cv2.line(img, (0, top_h), (w, top_h), CYAN, 1, cv2.LINE_AA)
    cv2.line(img, (0, h - bot_h), (w, h - bot_h), (70, 64, 58), 1, cv2.LINE_AA)

    live_r = 6 + int(2 * (0.5 + 0.5 * math.sin(t * 6)))
    cv2.circle(img, (int(28 * scale), top_h // 2), live_r, RED, -1, cv2.LINE_AA)
    typeface.draw(img, "LIVE", (int(42 * scale), int(12 * scale)), int(13 * scale), WHITE, True)
    typeface.draw(img, "RETROLENS", (w // 2, int(10 * scale)), int(20 * scale), WHITE, True, align="center")
    typeface.draw(
        img,
        f"{fps:.0f} FPS   {n_hands} HAND{'S' if n_hands != 1 else ''}",
        (w - int(20 * scale), int(14 * scale)),
        int(13 * scale),
        MUTED,
        False,
        align="right",
    )

    names = [f[1] for f in FILTERS]
    n = len(names)
    cy = h - bot_h // 2
    gap = int(108 * scale)
    pill_w, pill_h = int(118 * scale), int(36 * scale)
    for offset in range(-2, 3):
        i = (current + offset) % n
        cx = w // 2 + offset * gap
        label = names[i].upper()
        if offset == 0:
            fill_round_rect(
                img,
                cx - pill_w // 2,
                cy - pill_h // 2,
                cx + pill_w // 2,
                cy + pill_h // 2,
                PILL,
                0.75,
                18,
                CYAN,
            )
            typeface.draw(img, label, (cx, cy - int(12 * scale)), int(15 * scale), CYAN, True, align="center")
        else:
            fade = MUTED if abs(offset) == 1 else (120, 118, 116)
            typeface.draw(img, label, (cx, cy - int(10 * scale)), int(13 * scale), fade, False, align="center")

    elapsed = t - switch_t
    if elapsed < 1.15:
        fade = 1.0 - elapsed / 1.15
        label = FILTERS[current][1].upper()
        tw, th = typeface.measure(label, int(42 * scale), True)
        pad_x, pad_y = int(28 * scale), int(16 * scale)
        x1 = w // 2 - tw // 2 - pad_x
        y1 = h // 2 - th // 2 - pad_y - int(18 * scale)
        x2 = w // 2 + tw // 2 + pad_x
        y2 = h // 2 + th // 2 + pad_y - int(10 * scale)
        fill_round_rect(img, x1, y1, x2, y2, DARK, 0.55 * fade, 18, CYAN)
        col = tuple(int(c * fade + 20 * (1 - fade)) for c in WHITE)
        typeface.draw(img, label, (w // 2, y1 + int(10 * scale)), int(42 * scale), col, True, align="center")

    if show_hint:
        typeface.draw(
            img,
            "Pinch both index + thumbs to open a portal",
            (w // 2, int(h * 0.42)),
            int(16 * scale),
            WHITE,
            True,
            align="center",
        )
        typeface.draw(
            img,
            "Thumb + pinky  ·  index tips together  ·  ← → to cycle",
            (w // 2, int(h * 0.42 + 28 * scale)),
            int(13 * scale),
            MUTED,
            False,
            align="center",
        )


class Retrolens:
    def __init__(self):
        self.landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
                running_mode=VisionRunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.7,
                min_tracking_confidence=0.7,
            )
        )
        self.segmenter = None
        try:
            ImageSegmenter = mp.tasks.vision.ImageSegmenter
            ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
            self.segmenter = ImageSegmenter.create_from_options(
                ImageSegmenterOptions(
                    base_options=BaseOptions(model_asset_path="selfie_segmenter.tflite"),
                    running_mode=VisionRunningMode.VIDEO,
                    output_category_mask=True,
                )
            )
        except Exception as e:
            print("Segmenter tidak tersedia (pastikan file selfie_segmenter.tflite ada)", e)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.galaxy_src = make_galaxy(1920, 1080)
        self.galaxy_frame = None
        self.vignette = None
        self.vignette_key = None
        self.particles = Particles()
        self.current = 0
        self.gesture_triggered = False
        self.smooth_poly = None
        self.switch_t = 0.0
        self.fps = 0.0
        self.prev_t = time.time()
        self.fullscreen = False
        self.window_sized = False

    def cycle(self, step=1):
        self.current = (self.current + step) % len(FILTERS)
        self.switch_t = time.time()

    def run(self):
        if not self.cap.isOpened():
            print("Tidak bisa membuka kamera.")
            return

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        print("RETROLENS siap. q keluar · ← → ganti filter · f fullscreen")
        self.switch_t = time.time()

        while True:
            ok, img = self.cap.read()
            if not ok:
                break

            img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            scale = max(0.75, h / 720.0)
            t = time.time()
            dt = max(1e-3, t - self.prev_t)
            inst_fps = 1.0 / dt
            self.fps = self.fps * 0.9 + inst_fps * 0.1
            self.prev_t = t
            pulse = 0.5 + 0.5 * math.sin(t * 3.4)

            if self.vignette_key != (h, w):
                self.vignette = make_vignette(h, w)
                self.vignette_key = (h, w)
                self.galaxy_frame = cv2.resize(self.galaxy_src, (w, h), interpolation=cv2.INTER_LINEAR)

            frame_galaxy = self.galaxy_frame
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            timestamp_ms = time.time_ns() // 1_000_000
            results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

            filter_id, filter_label = FILTERS[self.current]
            mask_person = None
            if filter_id == "GALAXY" and self.segmenter is not None:
                seg_result = self.segmenter.segment_for_video(mp_image, timestamp_ms)
                if seg_result.category_mask is not None:
                    mask_person = seg_result.category_mask.numpy_view()
                    if mask_person.shape != (h, w):
                        mask_person = cv2.resize(mask_person, (w, h), interpolation=cv2.INTER_NEAREST)

            img = cv2.convertScaleAbs(img, alpha=1.06, beta=-6)
            img = np.clip(img.astype(np.float32) * self.vignette, 0, 255).astype(np.uint8)

            hands = list(results.hand_landmarks) if results.hand_landmarks else []
            n_hands = len(hands)
            change_filter = False
            pinch_thresh = max(36, int(0.032 * w))

            if n_hands >= 2:
                idx0 = hands[0][8]
                idx1 = hands[1][8]
                pt0 = (int(idx0.x * w), int(idx0.y * h))
                pt1 = (int(idx1.x * w), int(idx1.y * h))
                if math.hypot(pt0[0] - pt1[0], pt0[1] - pt1[1]) < pinch_thresh:
                    change_filter = True

            portal_raw = []
            for hand_lms in hands:
                thumb, index, pinky = hand_lms[4], hand_lms[8], hand_lms[20]
                tx, ty = int(thumb.x * w), int(thumb.y * h)
                ix, iy = int(index.x * w), int(index.y * h)
                px, py = int(pinky.x * w), int(pinky.y * h)
                if math.hypot(tx - px, ty - py) < pinch_thresh:
                    change_filter = True
                portal_raw.append([tx, ty])
                portal_raw.append([ix, iy])

            if change_filter:
                if not self.gesture_triggered:
                    self.cycle(1)
                    self.gesture_triggered = True
            else:
                self.gesture_triggered = False

            portal_open = False
            if len(portal_raw) == 4:
                target = order_portal(portal_raw)
                if self.smooth_poly is None or self.smooth_poly.shape != target.shape:
                    self.smooth_poly = target
                else:
                    self.smooth_poly = self.smooth_poly * 0.58 + target * 0.42
                poly = self.smooth_poly.astype(np.int32)
                x, y, bw, bh = cv2.boundingRect(poly)
                x, y = max(0, x), max(0, y)
                bw, bh = min(w - x, bw), min(h - y, bh)
                if bw > 8 and bh > 8:
                    portal_open = True
                    roi = img[y:y + bh, x:x + bw].copy()
                    filtered_roi = apply_filter(roi, filter_id, x, y, mask_person, frame_galaxy)
                    mask = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.fillPoly(mask, [poly - [x, y]], 255)
                    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    img[y:y + bh, x:x + bw] = np.where(mask_3 == 255, filtered_roi, roi)

                    shade = img.astype(np.float32)
                    full = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(full, [poly], 255)
                    outside = full == 0
                    shade[outside] *= 0.74
                    img = shade.astype(np.uint8)

                    glow_polygon(img, self.smooth_poly, CYAN, t)
                    if int(t * 24) != int((t - dt) * 24):
                        self.particles.emit(self.smooth_poly, n=2)
            else:
                self.smooth_poly = None
                margin_x, margin_y = int(w * 0.18), int(h * 0.22)
                draw_viewfinder(img, margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y, CYAN_SOFT, t)

            self.particles.update(img, dt)
            if hands:
                draw_hands(img, hands, pulse)
            draw_hud(img, self.current, self.fps, n_hands, t, self.switch_t, scale, show_hint=not portal_open)

            if not self.window_sized:
                cv2.resizeWindow(WIN, w, h)
                self.window_sized = True

            cv2.imshow(WIN, img)
            key = cv2.waitKeyEx(1)
            if key in (ord("q"), 27):
                break
            if key in (ord("d"), 83, 3, 2555904):
                self.cycle(1)
            if key in (ord("a"), 81, 2, 2424832):
                self.cycle(-1)
            if key == ord("f"):
                self.fullscreen = not self.fullscreen
                prop = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, prop)

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    Retrolens().run()
