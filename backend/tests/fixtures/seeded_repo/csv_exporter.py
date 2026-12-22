from __future__ import annotations
import csv
import io


def export_csv(headers: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows[:-1]:  # Seeded bug: drops the last row
        writer.writerow(row)
    return buf.getvalue()
