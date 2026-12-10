import hashlib
import csv
import base64
import io
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, UnidentifiedImageError

from experiments import chroma, jpeg, scores, variants
from quality import measure
from engine import analyze, differences, embed, features, recover

ROOT = Path(__file__).resolve().parent
DB = ROOT / "records.sqlite3"
app = FastAPI(title="Waveprint")


@contextmanager
def connect():
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS records (id BLOB PRIMARY KEY, issuer TEXT, width INT, height INT, reference BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value BLOB)")
        db.execute("INSERT OR IGNORE INTO settings VALUES ('key', ?)", (secrets.token_bytes(32),))
        db.execute("CREATE TABLE IF NOT EXISTS chroma_refs (id BLOB PRIMARY KEY, ref BLOB NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS jpeg50_refs (id BLOB PRIMARY KEY, ref BLOB NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS authorities (name TEXT PRIMARY KEY, digest BLOB UNIQUE NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS authorized_records (id BLOB PRIMARY KEY)")
        db.commit()
        yield db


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
def issue(file: UploadFile = File(), issuer: str = Form(min_length=1, max_length=100), issuance_key: str = Form("")):
    image = read_image(file)
    if not issuer.strip():
        raise HTTPException(422, "Enter a source identifier.")
    return issue_image(image, issuer.strip(), os.urandom(8), issuance_key)


def issue_image(image, issuer, identifier, issuance_key=""):
    with connect() as db:
        key = db.execute("SELECT value FROM settings WHERE name='key'").fetchone()[0]
        if issuance_key:
            digest = hashlib.sha256(issuance_key.encode()).digest()
            if not db.execute("SELECT 1 FROM authorities WHERE name=? AND digest=?", (issuer, digest)).fetchone():
                raise HTTPException(403, "The key does not match this registered issuer.")
            db.execute("INSERT INTO authorized_records VALUES (?)", (identifier,))
        marked = mark_image(image, identifier, key)
        coefficients = analyze(marked.convert("L"))[1]
        if recover(coefficients) != identifier:
            raise HTTPException(422, "This image cannot carry a readable mark. Try another image.")
        db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)",
                   (identifier, issuer.strip(), *image.size, features(coefficients).tobytes()))
        compressed = jpeg(marked, 50)
        jpeg_reference = features(analyze(compressed.convert("L"))[1])
        db.execute("INSERT INTO jpeg50_refs VALUES (?, ?)", (identifier, jpeg_reference.tobytes()))
        db.execute("INSERT INTO chroma_refs VALUES (?, ?)", (identifier, chroma(marked).tobytes()))
    psnr, ssim = measure(image, marked)
    return Response(png(marked), media_type="image/png", headers={
        "X-Embedding-PSNR": f"{psnr:.4f}", "X-Embedding-SSIM": f"{ssim:.6f}"})


@app.post("/api/verify")
def verify(file: UploadFile = File()):
    image = read_image(file)
    result = inspect_image(image)
    if result is None:
        return {"matched": False}
    identifier, issuer, labels, has_color = result
    with connect() as db:
        authorized = bool(db.execute("SELECT 1 FROM authorized_records WHERE id=?", (identifier,)).fetchone())
    return {"matched": True, "verified_issuer": authorized, "issuer": issuer, "flagged": int(np.count_nonzero(labels)),
            "color_checked": has_color, "overlay": encoded(annotate(image, labels))}


def inspect_image(image):
    coefficients = analyze(image.convert("L"))[1]
    identifier = recover(coefficients)
    with connect() as db:
        record = db.execute("SELECT issuer,width,height,reference FROM records WHERE id=?", (identifier,)).fetchone()
        if not record or tuple(record[1:3]) != image.size:
            return None
        jpeg_row = db.execute("SELECT ref FROM jpeg50_refs WHERE id=?", (identifier,)).fetchone()
        color = db.execute("SELECT ref FROM chroma_refs WHERE id=?", (identifier,)).fetchone()
        key = db.execute("SELECT value FROM settings WHERE name='key'").fetchone()[0]
    reference = np.frombuffer(record[3], dtype="float32").reshape(*coefficients.shape[:2], 3, 3)
    if jpeg_row:
        # Select one reference for the entire image so edits cannot choose their
        # own best-matching reference tile by tile.
        compressed = np.frombuffer(jpeg_row[0], dtype="float32").reshape(reference.shape)
        observed = features(coefficients)
        if np.abs(observed - compressed).mean() < np.abs(observed - reference).mean():
            reference = compressed
    mask = differences(coefficients, reference, identifier, key)
    labels = mask.astype(np.uint8)
    if color:
        current = chroma(image)
        stored = np.frombuffer(color[0], dtype="float32").reshape(current.shape)
        labels += 2 * (np.abs(current - stored).max(axis=-1) > 12).astype(np.uint8)
    return identifier, record[0], labels, bool(color)


def annotate(image, labels):
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay, "RGBA")
    colors = [(0, 0, 0), (235, 65, 50), (25, 115, 245), (163, 45, 193)]
    for row, col in np.argwhere(labels):
        x, y = int(col * 16), int(row * 16)
        draw.rectangle((x, y, x + 15, y + 15), fill=(*colors[labels[row, col]], 150))
    return overlay


def encoded(image):
    return base64.b64encode(png(image)).decode()


@app.post("/api/lab")
def lab(file: UploadFile = File(), x: int = Form(64, ge=0), y: int = Form(64, ge=0),
        size: int = Form(32, ge=1, le=512), quality: int = Form(75, ge=1, le=100)):
    image = read_image(file)
    if x >= image.width or y >= image.height:
        raise HTTPException(422, "Choose coordinates inside the image.")
    baseline = inspect_image(image)
    if baseline is None or baseline[2].any():
        raise HTTPException(422, "Upload an unmodified watermarked PNG issued on this installation.")
    rows, previews = [], []
    for name, variant, truth, compression in variants(image, x, y, size, quality):
        result = inspect_image(variant)
        matched = result is not None and result[0] == baseline[0]
        metrics = scores(result[2] if matched else None, truth)
        row = dict(scenario=name, source_matched=matched, jpeg_quality=compression,
                   x=x, y=y, size=size, width=image.width, height=image.height,
                   color_checked=baseline[3], true_blocks=int(truth.sum()), **metrics)
        rows.append(row)
        preview = annotate(variant, result[2]) if matched else variant.copy()
        preview.thumbnail((420, 320))
        previews.append(encoded(preview))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return {"rows": rows, "previews": previews, "csv": stream.getvalue()}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
