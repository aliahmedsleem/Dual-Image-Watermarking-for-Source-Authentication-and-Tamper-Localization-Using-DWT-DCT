"""Evaluate source recovery and tile localization on a directory of original images."""
import argparse
import csv
import io
import os
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image

import app
from experiments import scores, variants


def evaluate(path, qualities):
    with path.open("rb") as source:
        response = app.issue(UploadFile(source, filename=path.name), "Benchmark")
    with Image.open(io.BytesIO(response.body)) as image:
        baseline = app.inspect_image(image)
        if baseline is None:
            raise RuntimeError("Issued image lost its watermark")
        for index, quality in enumerate(qualities):
            for name, variant, truth, compression in variants(image, 64, 64, 32, quality):
                if index and compression is None:
                    continue
                result = app.inspect_image(variant)
                matched = result is not None and result[0] == baseline[0]
                metrics = scores(result[2] != 0, truth) if matched else dict.fromkeys(("tp", "fp", "fn", "tn", "iou"))
                yield dict(scenario=name, jpeg_quality=compression, matched=matched, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--qualities", nargs="+", type=int, default=[90, 75, 50])
    parser.add_argument("--out", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()
    if not args.folder.is_dir() or any(q < 1 or q > 100 for q in args.qualities):
        parser.error("Choose an existing folder and JPEG qualities from 1 to 100.")
    files = []
    for root, dirs, names in os.walk(args.folder):
        dirs[:] = [name for name in dirs if name.lower() not in {".venv", "site-packages"}
                   and not (Path(root, name) / "pyvenv.cfg").is_file()]
        files.extend(Path(root, name) for name in names
                     if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"})
    files.sort()
    if not files:
        parser.error("No PNG or JPEG files in the selected folder.")
    args.out.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=args.out))
    groups = defaultdict(list)
    with tempfile.TemporaryDirectory() as work, (output / "details.csv").open("w", newline="", encoding="utf-8-sig") as details, (output / "skipped.csv").open("w", newline="", encoding="utf-8-sig") as skipped:
        app.DB = Path(work) / "benchmark.sqlite3"
        writer = csv.DictWriter(details, fieldnames="image scenario jpeg_quality matched tp fp fn tn iou".split())
        writer.writeheader()
        errors = csv.writer(skipped)
        errors.writerow(["image", "reason"])
        for index, path in enumerate(files, 1):
            name = str(path.relative_to(args.folder))
            print(f"[{index}/{len(files)}] {name}", flush=True)
            try:
                rows = list(evaluate(path, list(dict.fromkeys(args.qualities))))
            except (HTTPException, OSError) as exc:
                errors.writerow([name, exc.detail if isinstance(exc, HTTPException) else str(exc)])
                continue
            for row in rows:
                writer.writerow(dict(image=name, **row))
                groups[row["scenario"], row["jpeg_quality"]].append(row)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as report:
        writer = csv.writer(report)
        writer.writerow(["scenario", "jpeg_quality", "images", "matched", "source_recovery_rate", "false_positive_blocks", "false_positive_rate_matched", "micro_iou_matched"])
        for (scenario, quality), rows in groups.items():
            matches = [r for r in rows if r["matched"]]
            tp, fp, fn, tn = (sum(r[key] for r in matches) for key in ("tp", "fp", "fn", "tn"))
            writer.writerow([scenario, quality, len(rows), len(matches), len(matches)/len(rows),
                             fp if matches else None, fp/(fp+tn) if fp+tn else None, tp/(tp+fp+fn) if tp+fp+fn else None])
    print(f"Results: {output.resolve()}")
    if not groups:
        parser.exit(1, "No images evaluated. See skipped.csv.\n")


if __name__ == "__main__":
    main()
