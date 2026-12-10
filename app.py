import base64
import io
import os
import secrets
import sqlite3
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, UnidentifiedImageError

from engine import analyze, differences, embed, features, recover

ROOT = Path(__file__).resolve().parent
DB = ROOT / "records.sqlite3"
app = FastAPI(title="Waveprint")


def connect():
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS records (id BLOB PRIMARY KEY, issuer TEXT, width INT, height INT, reference BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value BLOB)")
    db.execute("INSERT OR IGNORE INTO settings VALUES ('key', ?)", (secrets.token_bytes(32),))
    db.commit()
    return db


def read_image(file):
    data = file.file.read(10 * 1024 ** 2 + 1)
    if len(data) > 10 * 1024 ** 2:
        raise HTTPException(413, "Maximum file size is 10 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"} or min(image.size) < 256 or image.width * image.height > 4000000:
                raise HTTPException(422, "Choose PNG or JPEG, minimum 256 px per side, maximum 4 megapixels.")
            if "transparency" in image.info or "A" in image.getbands():
                return image.convert("RGBA")
            if image.mode in {"1", "L", "I", "I;16"}:
                return image.convert("L")
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Unreadable image.") from error


def png(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def mark_image(image, identifier, key):
    luminance = image.convert("L")
    marked = embed(luminance, identifier, key)
    if image.mode == "L":
        return Image.fromarray(marked)
    # Apply the brightness change equally to all three channels to retain hue.
    delta = marked.astype(np.int16) - np.asarray(luminance)
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    output = Image.fromarray(np.clip(rgb + delta[..., None], 0, 255).astype(np.uint8))
    if image.mode == "RGBA":
        output.putalpha(image.getchannel("A"))
    return output


@app.post("/api/embed")
def issue(file: UploadFile = File(), issuer: str = Form(min_length=1, max_length=100)):
    image = read_image(file)
    if not issuer.strip():
        raise HTTPException(422, "Enter a source identifier.")
    identifier = os.urandom(8)
    with connect() as db:
        key = db.execute("SELECT value FROM settings WHERE name='key'").fetchone()[0]
        marked = mark_image(image, identifier, key)
        coefficients = analyze(marked.convert("L"))[1]
        if recover(coefficients) != identifier:
            raise HTTPException(422, "This image cannot carry a readable mark. Try another image.")
        db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)",
                   (identifier, issuer.strip(), *image.size, features(coefficients).tobytes()))
    return Response(png(marked), media_type="image/png")


@app.post("/api/verify")
def verify(file: UploadFile = File()):
    image = read_image(file)
    coefficients = analyze(image.convert("L"))[1]
    identifier = recover(coefficients)
    with connect() as db:
        record = db.execute("SELECT issuer,width,height,reference FROM records WHERE id=?", (identifier,)).fetchone()
        if not record or tuple(record[1:3]) != image.size:
            return {"matched": False}
        key = db.execute("SELECT value FROM settings WHERE name='key'").fetchone()[0]
    reference = np.frombuffer(record[3], dtype="float32").reshape(*coefficients.shape[:2], 3, 3)
    mask = differences(coefficients, reference, identifier, key)
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay, "RGBA")
    for row, col in np.argwhere(mask):
        x, y = int(col * 16), int(row * 16)
        draw.rectangle((x, y, x + 15, y + 15), fill=(222, 53, 50, 110))
    return {"matched": True, "issuer": record[0], "flagged": int(mask.sum()),
            "overlay": base64.b64encode(png(overlay)).decode()}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
