#!/usr/bin/env python3
"""Reconstruct the complete Revision R1 prediction directory from Figshare sub-archives.

Verifies all 750 NPZ files byte-for-byte against PREDICTION_ARCHIVE_INDEX.csv without retraining.

Usage:
    python reconstruct_predictions.py --input-dir . --output-dir ./reconstructed_outputs
    python reconstruct_predictions.py --input-dir . --output-dir ./reconstructed_outputs --build-combined-zip ./ecg_predictions_revision_r1_reconstructed.zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import zipfile
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Reconstruct and verify all 750 Revision R1 NPZ prediction files.")
    ap.add_argument("--input-dir", type=Path, default=Path("."), help="Directory containing sub-archives and PREDICTION_ARCHIVE_INDEX.csv")
    ap.add_argument("--output-dir", type=Path, default=Path("reconstructed_predictions"), help="Target root directory for extracted files")
    ap.add_argument("--build-combined-zip", type=Path, default=None, help="Optional path to write a combined ZIP (note: ZIP container bytes may differ from original upload; individual NPZs are byte-identical)")
    args = ap.parse_args()

    index_csv = args.input_dir / "PREDICTION_ARCHIVE_INDEX.csv"
    with open(index_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_archive = defaultdict(list)
    for r in rows:
        by_archive[r["Sub_Archive"]].append(r)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    verified = 0
    combined_entries = []

    for zname in sorted(by_archive):
        zpath = args.input_dir / zname
        if not zpath.exists():
            raise FileNotFoundError(f"Missing required sub-archive: {zpath}")
        with zipfile.ZipFile(zpath, "r") as zf:
            for r in by_archive[zname]:
                arc = r["Archive_Relative_Path"]
                raw = zf.read(arc)
                actual_sz = len(raw)
                actual_sha = hashlib.sha256(raw).hexdigest()
                if actual_sz != int(r["File_Size"]) or actual_sha != r["SHA256"]:
                    raise RuntimeError(f"Checksum mismatch for {r['Filename']}: got {actual_sha}, expected {r['SHA256']}")
                out_file = args.output_dir / r["Original_Manifest_Path"]
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(raw)
                verified += 1
                if args.build_combined_zip is not None:
                    combined_entries.append((arc, out_file))

    if args.build_combined_zip is not None:
        with zipfile.ZipFile(args.build_combined_zip, "w", compression=zipfile.ZIP_STORED) as zout:
            for arc, out_file in sorted(combined_entries, key=lambda x: x[0]):
                zout.write(out_file, arcname=arc)

    print(f"VERIFIED {verified}/{len(rows)} Revision R1 NPZ prediction files cleanly into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
