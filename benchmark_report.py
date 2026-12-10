"""Write an offline HTML view of a completed benchmark run."""
import csv
from html import escape


def read_rows(directory, name):
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    headings = "".join(f'<th scope="col">{escape(title)}</th>' for title in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="scroll"><table><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def write_report(directory):
    summary = read_rows(directory, "summary.csv")
    details = read_rows(directory, "details.csv")
    skipped = read_rows(directory, "skipped.csv")
    overview = table(["Scenario", "JPEG quality", "Sources recovered", "False positives", "Micro IoU"],
                     ((r["scenario"], r["jpeg_quality"] or "—", f'{r["matched"]} / {r["images"]}',
                       r["false_positive_blocks"] or "—", format(float(r["micro_iou_matched"]), ".3f")
                       if r["micro_iou_matched"] else "—") for r in summary))
    by_image = {}
    for row in details:
        by_image.setdefault(row["image"], []).append(row)
    sections = []
    for name, rows in by_image.items():
        breakdown = table(["Scenario", "Quality", "Source", "Detected edit blocks", "Missed edit blocks",
                           "False: brightness", "False: color", "False: both"],
                          ((r["scenario"], r["jpeg_quality"] or "—",
                            "Recovered" if r["matched"] == "True" else "Unrecovered",
                            *(r.get(key) or "—" for key in ("tp", "fn", "fp_brightness", "fp_color", "fp_both")))
                           for r in rows))
        sections.append(f"<details><summary>{escape(name)}</summary>{breakdown}</details>")
    skipped_section = ""
    if skipped:
        skipped_section = "<h2>Skipped files</h2>" + table(["File", "Reason"],
                                                           ((r["image"], r["reason"]) for r in skipped))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waveprint benchmark results</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f8f6;color:#173c34;font:16px/1.5 system-ui}}
main{{margin:auto;max-width:1160px;padding:36px 5%}}header,details,.scroll{{background:white;border:1px solid #ccded6;border-radius:12px}}
header,details{{padding:16px;margin:12px 0}}h1{{margin:4px 0}}h2{{margin:28px 0 8px}}a{{color:#126454;margin-right:16px}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px 14px;text-align:left;border-bottom:1px solid #e1ebe6}}
th{{background:#e2f1e9}}summary{{cursor:pointer;font-weight:650}}details[open] summary{{margin-bottom:12px}}
</style><main><header>Waveprint<h1>Benchmark results</h1>{len(by_image)} evaluated images · {len(skipped)} skipped · {len(details)} trials</header>
<h2>Scenario summary</h2><p>Localization metrics cover recovered sources. A dash indicates an unavailable or undefined value.</p>{overview}
<h2>Results by image</h2>{''.join(sections)}{skipped_section}<h2>CSV files</h2>
<a href="summary.csv">Summary</a><a href="details.csv">Details</a><a href="skipped.csv">Skipped files</a></main></html>"""
    path = directory / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
