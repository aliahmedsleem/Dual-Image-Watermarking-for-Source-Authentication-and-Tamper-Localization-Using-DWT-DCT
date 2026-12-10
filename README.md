# Dual Image Watermarking for Source Authentication and Tamper Localization Using DWT–DCT

Waveprint is a standalone FastAPI web application with a responsive English UI and no application login.

## Run on Windows (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Embed a source label, download the watermarked PNG, and open it in Verify. Edit a small patch without resizing and verify again.

## Method and scope

Each 16×16 tile undergoes a single-level Haar transform. The DCT of its approximation band carries one repeated issuance-ID bit and one keyed location bit in separate coefficients. Quantization parity encodes each bit. The verifier votes across tiles and looks up the issuance record. It compares low-frequency features with stored features of the issued PNG, using local-bit mismatches to increase sensitivity. Red tiles indicate suspected edits.

Keep records.sqlite3 to preserve the local key and issuance records. The label is supplied by the operator and does not establish an organization's legal identity. Color inputs retain color, and verification uses luminance at the original dimensions. Previously issued grayscale images use the same records and key. Color-only edits, severe compression, geometric transforms and small edits can be missed or produce false positives. Empirical compression robustness and localization accuracy require dataset evaluation.

## Registered issuers

From the server console, create a key with `python issuer_admin.py "University Media Lab"`. Use the printed secret in the optional issuance key field with the same name. Store it privately. Use `--rotate` to replace a lost key. Verification is public and explicitly distinguishes self-declared labels (including previous records) from keyed issuance. Use HTTPS for remote issuance.

## Embedding quality and controlled comparison

Each download reports RGB PSNR and luminance SSIM against the decoded original before JPEG compression. SSIM uses an 11-pixel Gaussian window with sigma 1.5 and population covariance. Alpha is excluded. Metrics appear in details.csv and in each image section of report.html. Run `python benchmark.py samples --open-report` to compare. The isolated benchmark uses a fixed local test key and derives the image ID from SHA-256 and relative path. Comparisons require matching hashes, protocol, file paths, scenarios and JPEG qualities. Earlier reports remain readable. Production issuance still uses random identifiers and the installation key.
