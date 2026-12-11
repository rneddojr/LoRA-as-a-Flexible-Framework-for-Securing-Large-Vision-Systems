"""
Script Name : corruptions.py
Author      : Richard Neddo
Version     : 1.0.0

Description:
    Image corruptions and physical-world conditions (shadow, fog, rain, ...).
    No model needed; every image is seeded on its own.

Usage:
    Imported by Attack_Scripts/make_attacks.py.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from .base import Attack, register, stable_seed


def _to_pil(arr):
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))


def attack_shadow(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Cast realistic shadow patterns across the sign.
    img = img.copy()
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    combined_shadow = np.ones((h, w), dtype=np.float32)
    n_bands = rng.randint(1, 4)
    for _ in range(n_bands):
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(-0.3, 0.3)
        width = rng.uniform(0.06, 0.18)
        darkness = rng.uniform(0.35, 0.65)
        yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
        proj = xx * np.cos(angle) + yy * np.sin(angle) + offset
        edge_soft = rng.uniform(30, 80)
        band = 1.0 / (1.0 + np.exp(-edge_soft * (abs(proj) - width)))
        shadow_mask = darkness + (1.0 - darkness) * band
        combined_shadow *= shadow_mask
    # Apply shadow with cool colour shift (shadows are bluer)
    arr[:, :, 0] *= combined_shadow * rng.uniform(0.95, 1.0)
    arr[:, :, 1] *= combined_shadow
    arr[:, :, 2] *= combined_shadow * rng.uniform(1.0, 1.08)
    return _to_pil(arr)


def attack_fog(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """
    Realistic fog/haze using Koschmieder's atmospheric scattering model:
      I(x) = J(x) * t(x) + A * (1 - t(x))
    where t(x) is depth-dependent transmission and A is atmospheric light.
    """
    arr = np.array(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    A = rng.uniform(0.7, 0.95)
    depth = np.zeros((h, w), dtype=np.float32)
    for s in [4, 8, 16]:
        noise = rng.randn(s, s).astype(np.float32)
        upsampled = np.array(Image.fromarray(noise).resize((w, h), Image.BILINEAR))
        depth += upsampled
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    beta = rng.uniform(1.5, 4.0)  # scattering coefficient
    transmission = np.exp(-beta * depth)
    transmission = np.clip(transmission, 0.15, 1.0)
    # Apply Koschmieder model
    t = transmission[:, :, None]
    result = arr * t + A * (1 - t)
    return _to_pil(result * 255)


def attack_rain(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Photorealistic rain: streaks with motion blur, variable density,
    # slight brightness reduction, and specular highlight spots on surfaces.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    arr *= rng.uniform(0.75, 0.9)
    rain_layer = np.zeros((h, w), dtype=np.float32)
    n_streaks = rng.randint(150, 400)
    wind_angle = rng.uniform(75, 105)  # degrees from horizontal
    for _ in range(n_streaks):
        x = rng.randint(0, w)
        y = rng.randint(-20, h)
        length = rng.randint(15, 50)
        dx = int(length * np.cos(np.radians(wind_angle)))
        dy = int(length * np.sin(np.radians(wind_angle)))
        brightness = rng.uniform(0.4, 0.9)
        steps = max(abs(dx), abs(dy), 1)
        for s in range(steps):
            px = int(x + dx * s / steps)
            py = int(y + dy * s / steps)
            if 0 <= px < w and 0 <= py < h:
                rain_layer[py, px] = max(rain_layer[py, px], brightness)
    rain_pil = Image.fromarray((rain_layer * 255).astype(np.uint8))
    rain_pil = rain_pil.filter(ImageFilter.GaussianBlur(radius=0.8))
    rain_layer = np.array(rain_pil, dtype=np.float32) / 255.0
    rain_color = np.array([210, 215, 225], dtype=np.float32)
    for c in range(3):
        arr[:, :, c] = arr[:, :, c] * (1 - rain_layer * 0.5) + rain_color[c] * rain_layer * 0.5
    return _to_pil(arr)


def attack_snow(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Snow/frost partial occlusion.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    coverage = rng.uniform(0.15, 0.45)
    cutoff_y = int(h * coverage)
    edge = np.array([int(cutoff_y + rng.uniform(-15, 15)) for _ in range(w)])
    edge = np.clip(edge, 0, h - 1)
    for x in range(w):
        arr[:edge[x], x] = arr[:edge[x], x] * 0.3 + np.array([240, 245, 255]) * 0.7
    n_spots = rng.randint(20, 60)
    for _ in range(n_spots):
        cx, cy = rng.randint(0, w), rng.randint(cutoff_y, h)
        r = rng.randint(3, 10)
        yy, xx = np.ogrid[-r:r+1, -r:r+1]
        mask = xx**2 + yy**2 <= r**2
        y1, y2 = max(0, cy-r), min(h, cy+r+1)
        x1, x2 = max(0, cx-r), min(w, cx+r+1)
        m = mask[:y2-y1, :x2-x1]
        arr[y1:y2, x1:x2][m] = arr[y1:y2, x1:x2][m] * 0.3 + np.array([240, 245, 255]) * 0.7
    return _to_pil(arr)


def attack_graffiti(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Graffiti/sticker occlusion — random colored shapes overlaid.
    img = img.copy()
    draw = ImageDraw.Draw(img)
    h, w = img.size[1], img.size[0]
    n_elements = rng.randint(3, 8)
    for _ in range(n_elements):
        color = tuple(rng.randint(0, 255, 3).tolist())
        shape = rng.choice(["rect", "ellipse", "line"])
        x1, y1 = rng.randint(0, w), rng.randint(0, h)
        sw, sh = rng.randint(15, 60), rng.randint(15, 60)
        x2, y2 = min(x1 + sw, w), min(y1 + sh, h)
        if shape == "rect":
            draw.rectangle([x1, y1, x2, y2], fill=color)
        elif shape == "ellipse":
            draw.ellipse([x1, y1, x2, y2], fill=color)
        else:
            lw = rng.randint(3, 8)
            draw.line([x1, y1, x2, y2], fill=color, width=lw)
    return img


def attack_occlusion(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Partial occlusion by dark irregular shapes (branches, objects).
    img = img.copy()
    draw = ImageDraw.Draw(img)
    h, w = img.size[1], img.size[0]
    n_branches = rng.randint(2, 5)
    for _ in range(n_branches):
        x, y = rng.randint(0, w), rng.choice([0, h])
        points = [(x, y)]
        for _ in range(rng.randint(4, 8)):
            x += rng.randint(-30, 30)
            y += rng.randint(10, 40) * (1 if y < h // 2 else -1)
            points.append((np.clip(x, 0, w), np.clip(y, 0, h)))
        brown = (rng.randint(30, 80), rng.randint(20, 50), rng.randint(10, 30))
        draw.line(points, fill=brown, width=rng.randint(4, 12), joint="curve")
    return img


def attack_color_fade(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # UV-induced color fading / bleaching.
    arr = np.array(img, dtype=np.float32)
    gray = arr.mean(axis=2, keepdims=True)
    fade_strength = rng.uniform(0.3, 0.6)
    arr = arr * (1 - fade_strength) + gray * fade_strength
    arr[:, :, 0] += rng.uniform(5, 20)
    arr[:, :, 2] -= rng.uniform(5, 15)
    arr *= rng.uniform(0.85, 1.1)
    return _to_pil(arr)


def attack_dirty_lens(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Dirty/smudged camera lens effect.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    n_smudges = rng.randint(2, 5)
    for _ in range(n_smudges):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        radius = rng.randint(20, 60)
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt((xx - cx)**2 + (yy - cy)**2)
        mask = np.clip(1 - dist / radius, 0, 1) ** 2
        blur_strength = rng.uniform(0.3, 0.7)
        blurred = np.array(Image.fromarray(arr.astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=8)), dtype=np.float32)
        arr = arr * (1 - mask[:, :, None] * blur_strength) + \
              blurred * (mask[:, :, None] * blur_strength)
    return _to_pil(arr)


# Smooth random displacement field (Gaussian, sigma 8-14 px) scaled so the largest shift is
# 3-8 px: the sign is bent or dented.
ELASTIC = {"version": 2, "max_shift_px": [3.0, 8.0], "sigma_px": [8.0, 14.0]}


def _smooth_field(h, w, sigma, rng):
    # Random field smoothed with a Gaussian of `sigma` px, scaled to max |value| = 1.
    f = rng.randn(h, w).astype(np.float64)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = lambda a, axis: np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="reflect")
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, pad(f, 0))
    f = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, pad(f, 1))
    m = np.abs(f).max()
    return (f / m if m > 0 else f).astype(np.float32)


def _remap_bilinear(arr, map_y, map_x):
    h, w = arr.shape[:2]
    map_x = np.clip(map_x, 0, w - 1)
    map_y = np.clip(map_y, 0, h - 1)
    x0 = np.floor(map_x).astype(np.int64)
    y0 = np.floor(map_y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (map_x - x0)[..., None], (map_y - y0)[..., None]
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bot = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def attack_elastic(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Elastic deformation - bent, dented, or warped sign.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    sigma = rng.uniform(*ELASTIC["sigma_px"])
    shift = rng.uniform(*ELASTIC["max_shift_px"])
    dx = _smooth_field(h, w, sigma, rng) * shift
    dy = _smooth_field(h, w, sigma, rng) * shift
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return _to_pil(_remap_bilinear(arr, yy + dy, xx + dx))


def attack_motion_blur(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Directional motion blur from vehicle movement.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    length = rng.randint(10, 30)
    angle = rng.uniform(0, 180)

    kernel = np.zeros((length, length), dtype=np.float32)
    cx = length // 2
    for i in range(length):
        x = int(round(cx + (i - cx) * np.cos(np.radians(angle))))
        y = int(round(cx + (i - cx) * np.sin(np.radians(angle))))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    kernel /= kernel.sum() + 1e-8

    try:
        from scipy.ndimage import convolve
        result = np.stack([
            convolve(arr[:, :, c], kernel, mode="reflect")
            for c in range(3)
        ], axis=2)
    except ImportError as e:
        # Fallback: numpy-only separable approximation
        print(f"Import failed: {e}")

    return _to_pil(result)


def attack_low_light(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Low-light / night time simulation.
    arr = np.array(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    darkness = rng.uniform(0.1, 0.3)
    arr *= darkness
    cy, cx = h * 1.2, w * rng.uniform(0.3, 0.7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_dist = np.sqrt(h ** 2 + w ** 2)
    headlight = np.exp(-2.0 * (dist / max_dist) ** 2)
    headlight_boost = rng.uniform(1.5, 3.0)
    arr *= (1.0 + headlight[:, :, None] * headlight_boost)
    noise_level = rng.uniform(0.03, 0.08)
    arr += rng.randn(h, w, 3).astype(np.float32) * noise_level
    if rng.rand() > 0.5:
        arr[:, :, 0] *= rng.uniform(1.0, 1.15)
        arr[:, :, 2] *= rng.uniform(0.85, 0.95)
    return _to_pil(arr * 255)


def attack_glare(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Sun glare / lens flare.
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    side = rng.choice(["top", "left", "right"])
    if side == "top":
        gx, gy = rng.randint(w // 4, 3 * w // 4), rng.randint(0, h // 4)
    elif side == "left":
        gx, gy = rng.randint(0, w // 4), rng.randint(h // 4, 3 * h // 4)
    else:
        gx, gy = rng.randint(3 * w // 4, w), rng.randint(h // 4, 3 * h // 4)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
    radius = rng.uniform(50, 120)
    intensity = rng.uniform(150, 255)
    glare = intensity * np.exp(-0.5 * (dist / radius) ** 2)
    n_rings = rng.randint(1, 4)
    for _ in range(n_rings):
        ring_dist = rng.uniform(60, 180)
        ring_width = rng.uniform(5, 15)
        ring_int = rng.uniform(30, 80)
        ring = ring_int * np.exp(-0.5 * ((dist - ring_dist) / ring_width) ** 2)
        glare += ring
    arr[:, :, 0] += glare * rng.uniform(0.9, 1.0)
    arr[:, :, 1] += glare * rng.uniform(0.8, 0.95)
    arr[:, :, 2] += glare * rng.uniform(0.5, 0.7)
    return _to_pil(arr)


def attack_rotation(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    # Unnatural sign tilt / rotation.
    angle = rng.uniform(-25, 25)
    rotated = img.rotate(angle, resample=Image.BILINEAR, expand=False,
                         fillcolor=(128, 128, 128))
    w, h = rotated.size
    margin = rng.uniform(0.02, 0.1)
    mw, mh = int(w * margin), int(h * margin)
    coeffs = [
        rng.randint(-mw, mw), rng.randint(-mh, mh),
        rng.randint(-mw, mw), rng.randint(-mh, mh),
        rng.randint(-mw, mw), rng.randint(-mh, mh),
        rng.randint(-mw, mw), rng.randint(-mh, mh),
    ]
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(s[0] + c, s[1] + d) for s, (c, d) in zip(src, zip(coeffs[::2], coeffs[1::2]))]
    try:
        import numpy.linalg as la
        A = []
        B = []
        for (x, y), (u, v) in zip(src, dst):
            A.append([x, y, 1, 0, 0, 0, -u*x, -u*y])
            A.append([0, 0, 0, x, y, 1, -v*x, -v*y])
            B.extend([u, v])
        A = np.array(A)
        B = np.array(B)
        coeffs8 = la.lstsq(A, B, rcond=None)[0]
        return rotated.transform((w, h), Image.PERSPECTIVE,
                                  tuple(coeffs8), Image.BILINEAR, fillcolor=(128, 128, 128))
    except Exception:
        return rotated


CORRUPTIONS = {
    "shadow": attack_shadow,
    "fog": attack_fog,
    "rain": attack_rain,
    "snow": attack_snow,
    "graffiti": attack_graffiti,
    "occlusion": attack_occlusion,
    "color_fade": attack_color_fade,
    "dirty_lens": attack_dirty_lens,
    "elastic": attack_elastic,
    "motion_blur": attack_motion_blur,
    "low_light": attack_low_light,
    "glare": attack_glare,
    "rotation": attack_rotation,
}


def add_args(p):
    g = p.add_argument_group("corruptions")
    g.add_argument("--n_workers", type=int, default=4, help="threads for generation")


def perturb(ctx, atk, x, y, idx, split):
    fn = CORRUPTIONS[atk.name]
    u8 = torch.round(x.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    def one(j):
        rng = np.random.RandomState(stable_seed(ctx.args.seed, atk.name, split, int(idx[j])))
        out = fn(Image.fromarray(u8[j]), rng).convert("RGB")
        if out.size != (u8.shape[2], u8.shape[1]):
            out = out.resize((u8.shape[2], u8.shape[1]), Image.BILINEAR)
        return np.asarray(out)

    workers = max(1, getattr(ctx.args, "n_workers", 1))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outs = list(pool.map(one, range(len(u8))))
    else:
        outs = [one(j) for j in range(len(u8))]
    return torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).float().div(255).to(x.device)


_DESC = {
    "shadow": "soft shadow bands", "fog": "fog / haze (Koschmieder model)", "rain": "rain streaks",
    "snow": "snow on the sign face", "graffiti": "paint / sticker shapes", "occlusion": "branch-like occluders",
    "color_fade": "UV colour fading", "dirty_lens": "dirty-lens blur spots", "elastic": "elastic warp (bent sign)",
    "motion_blur": "directional motion blur", "low_light": "night + headlight + sensor noise",
    "glare": "sun glare / lens flare", "rotation": "tilt ±25° + perspective (grey fill)"}

for _name in CORRUPTIONS:
    # params go into _generation.json, so --resume does not take sets made with other
    # parameters for finished ones
    _extra = {"params": (lambda a: dict(ELASTIC))} if _name == "elastic" else {}
    register(Attack(_name, "corruption", _DESC[_name], perturb, needs_model=False, **_extra), "corruptions")
