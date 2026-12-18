import cv2
import numpy as np
from PIL import Image


def crop_timelapse_ui(img: np.ndarray) -> np.ndarray:
    """Trims GEE header, blue banner, bottom timeline, and top-right mini-map."""
    h, w = img.shape[:2]
    return img[int(h * 0.17):int(h * 0.88), int(w * 0.10):int(w * 0.83)]


def analyze_change(before_pil: Image.Image, after_pil: Image.Image, sensitivity: int = 32, auto_crop: bool = True):
    before = cv2.cvtColor(np.array(before_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    after = cv2.cvtColor(np.array(after_pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    if auto_crop:
        before = crop_timelapse_ui(before)
        after = crop_timelapse_ui(after)

    h, w = before.shape[:2]
    after = cv2.resize(after, (w, h))

    # Perceptual LAB color difference
    before_lab = cv2.cvtColor(before, cv2.COLOR_BGR2LAB)
    after_lab = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)
    diff_lab = before_lab.astype("float32") - after_lab.astype("float32")
    diff_gray = np.clip(np.sqrt(np.sum(diff_lab ** 2, axis=2)), 0, 255).astype("uint8")

    blurred = cv2.GaussianBlur(diff_gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, sensitivity, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Pseudo-Vegetation Index shift
    def green_ratio(bgr):
        b, g, r = cv2.split(bgr.astype("float32"))
        veg = (g - r) / (g + r - b + 1e-5)
        return float(np.mean(veg > 0.05) * 100)

    veg_delta = green_ratio(after) - green_ratio(before)

    changed_pixels = int(np.count_nonzero(mask))
    total_pixels = mask.size
    change_pct = round((changed_pixels / total_pixels) * 100, 2)

    if change_pct >= 25:
        severity = "CRITICAL"
    elif change_pct >= 12:
        severity = "HIGH"
    elif change_pct >= 5:
        severity = "MODERATE"
    else:
        severity = "LOW"

    # Red highlight overlay + yellow hotspot boxes
    red_tint = np.zeros_like(after)
    red_tint[:, :, 2] = 255
    overlay = np.where(mask[:, :, None] == 255, cv2.addWeighted(after, 0.5, red_tint, 0.5, 0), after)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hotspot_count = 0
    for cnt in contours:
        if cv2.contourArea(cnt) > (total_pixels * 0.002):
            x, y, cw, ch = cv2.boundingRect(cnt)
            cv2.rectangle(overlay, (x, y), (x + cw, y + ch), (0, 255, 255), 2)
            hotspot_count += 1

    heatmap = cv2.applyColorMap(cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_JET)
    heatmap_blend = cv2.addWeighted(after, 0.55, heatmap, 0.45, 0)

    return {
        "before_img": Image.fromarray(cv2.cvtColor(before, cv2.COLOR_BGR2RGB)),
        "after_img": Image.fromarray(cv2.cvtColor(after, cv2.COLOR_BGR2RGB)),
        "overlay_img": Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)),
        "heatmap_img": Image.fromarray(cv2.cvtColor(heatmap_blend, cv2.COLOR_BGR2RGB)),
        "metrics": {
            "change_pct": change_pct,
            "veg_delta": round(veg_delta, 2),
            "hotspots": hotspot_count,
            "severity": severity,
        },
    }