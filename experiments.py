"""Generate controlled variants and score predicted masks on the 16-pixel grid."""
import io

import numpy as np
from PIL import Image, ImageDraw

from engine import TILE


def chroma(image):
    channels = np.asarray(image.convert("RGB").convert("YCbCr"))[..., 1:]
    height, width = channels.shape[:2]
    padded = np.pad(channels, ((0, -height % TILE), (0, -width % TILE), (0, 0)), mode="edge")
    tiles = padded.reshape(padded.shape[0] // TILE, TILE, -1, TILE, 2)
    return tiles.mean(axis=(1, 3)).astype("float32")


def jpeg(image, quality):
    stream = io.BytesIO()
    image.convert("RGB").save(stream, "JPEG", quality=quality)
    stream.seek(0)
    with Image.open(stream) as result:
        return result.convert("RGB")


def variants(image, x, y, size, quality):
    box = (x, y, min(image.width, x + size), min(image.height, y + size))
    rgb = image.convert("RGB")
    truth = np.zeros(((image.height + 15) // TILE, (image.width + 15) // TILE), dtype=bool)
    yield "Original", rgb, truth, None
    yield "JPEG", jpeg(rgb, quality), truth, quality
    edit_mask = truth.copy()
    edit_mask[y // TILE:(box[3] + 15) // TILE, x // TILE:(box[2] + 15) // TILE] = True
    colored = rgb.copy()
    region = np.array(rgb.crop(box).convert("YCbCr"))
    cb = region[..., 1]
    shift = 48 if cb.mean() < 128 else -48
    region[..., 1] = np.clip(cb.astype(int) + shift, 0, 255)
    colored.paste(Image.fromarray(region, "YCbCr").convert("RGB"), box)
    yield "Recolor", colored, edit_mask, None
    yield "Recolor + JPEG", jpeg(colored, quality), edit_mask, quality
    covered = rgb.copy()
    fill = "white" if np.asarray(rgb.crop(box).convert("L")).mean() < 128 else "black"
    ImageDraw.Draw(covered).rectangle((x, y, box[2]-1, box[3]-1), fill=fill)
    yield "Cover", covered, edit_mask, None


def scores(labels, truth):
    if labels is None:
        return dict.fromkeys(("tp", "fp", "fn", "tn", "iou", "fp_brightness", "fp_color", "fp_both"))
    predicted = labels != 0
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    return dict(fp_brightness=int(((labels == 1) & ~truth).sum()),
                fp_color=int(((labels == 2) & ~truth).sum()),
                fp_both=int(((labels == 3) & ~truth).sum()),
                tp=tp, fp=fp, fn=fn, tn=int((~predicted & ~truth).sum()),
                iou=tp / (tp + fp + fn) if tp + fp + fn else None)
