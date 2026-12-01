"""Download and inspect 1-2 years of Kelmarsh wind farm SCADA & event data from Zenodo."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import requests

ZENODO_RECORD_ID = "16807551"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
USER_AGENT = "WindSentinel/0.1 (open-data-research)"

DEFAULT_YEARS = ["2021", "2022"]
STATIC_FILES = [
    "Kelmarsh_WT_static.csv",
    "Kelmarsh_WT_dataSignalMapping.csv",
]


def fetch_record_metadata() -> dict:
    """Fetch official Zenodo record metadata and file manifest."""
    resp = requests.get(
        ZENODO_API_URL,
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def md5_file(path: Path) -> str:
    """Compute MD5 hex digest of a local file."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> Path:
    """Stream-download a file if missing or checksum-mismatched."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5:
        if md5_file(dest) == expected_md5:
            print(f"[skip] {dest.name} (checksum verified)")
            return dest
        print(f"[re-download] {dest.name} (checksum mismatch)")
    elif dest.exists():
        print(f"[skip] {dest.name} (already exists)")
        return dest

    print(f"[download] {dest.name} <- {url}")
    with requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        next_report = 25 * 1024 * 1024
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with tmp_dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total and downloaded >= next_report:
                    pct = 100.0 * downloaded / total
                    print(f"  ... {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)")
                    next_report += 25 * 1024 * 1024
        tmp_dest.replace(dest)

    if expected_md5:
        actual_md5 = md5_file(dest)
        if actual_md5 != expected_md5:
            raise RuntimeError(
                f"Checksum mismatch for {dest.name}: expected {expected_md5}, got {actual_md5}"
            )
    print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Extract a ZIP archive if target directory is empty or missing."""
    marker = extract_dir / ".extracted"
    if marker.exists():
        files = sorted(p for p in extract_dir.rglob("*") if p.is_file() and p.name != ".extracted")
        print(f"[skip] {zip_path.name} already extracted ({len(files)} files)")
        return files

    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path.name} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    files = sorted(p for p in extract_dir.rglob("*") if p.is_file() and p.name != ".extracted")
    print(f"[done] extracted {len(files)} files")
    return files


def read_greenbyte_csv(csv_path: Path) -> tuple[pd.DataFrame, int]:
    """Read a Greenbyte/Kelmarsh CSV, handling leading '#' metadata lines and '# Header'."""
    skip = 0
    header_line_idx: int | None = None
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for idx in range(30):
            line = f.readline()
            if not line:
                break
            stripped = line.lstrip()
            if stripped.startswith("#"):
                # Greenbyte SCADA data puts '# Date and time,...' on the header line
                if "," in stripped and "Date and time" in stripped:
                    header_line_idx = idx
                    break
                skip += 1
            else:
                header_line_idx = idx
                break

    if header_line_idx is not None and skip == header_line_idx:
        df = pd.read_csv(csv_path, skiprows=skip, low_memory=False)
        # Strip leading '# ' from first column name if Greenbyte prefixed it
        df.columns = [c.lstrip("# ").strip() if i == 0 else c for i, c in enumerate(df.columns)]
        return df, skip

    df = pd.read_csv(csv_path, skiprows=skip, low_memory=False)
    return df, skip


def inspect_csv_summary(csv_path: Path, sample_head_lines: bool = False) -> None:
    """Inspect a real CSV file without assuming column names."""
    df, skip = read_greenbyte_csv(csv_path)
    if sample_head_lines:
        print(f"\n--- Raw first {skip + 3} lines of {csv_path.name} ---")
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            for idx in range(skip + 3):
                line = f.readline()
                if not line:
                    break
                print(f"  L{idx + 1}: {line.rstrip()[:160]}")

    print(f"\nFile: {csv_path.name}")
    print(f"  skiprows={skip}, shape={df.shape}")
    print(f"  columns ({len(df.columns)}): {list(df.columns[:25])}{' ...' if len(df.columns) > 25 else ''}")
    if len(df) > 0:
        first_col = df.columns[0]
        print(f"  first column '{first_col}' range: {df[first_col].iloc[0]} -> {df[first_col].iloc[-1]}")
        na_pct = (df.isna().mean() * 100).sort_values(ascending=False).head(8)
        print("  top missingness (%):", {k: round(float(v), 2) for k, v in na_pct.items()})


def inspect_dataset(raw_dir: Path) -> None:
    """Print an inspection summary of static and SCADA/status CSV files."""
    print("\n================ KELMARSH DATA INSPECTION ================")
    for static_name in STATIC_FILES:
        p = raw_dir / static_name
        if p.exists():
            inspect_csv_summary(p, sample_head_lines=True)

    all_csvs = sorted(raw_dir.glob("scada_*/*.csv"))
    if not all_csvs:
        all_csvs = sorted(raw_dir.glob("scada_*/**/*.csv"))
    print(f"\nTotal extracted CSVs across selected years: {len(all_csvs)}")
    for p in all_csvs:
        print(f"  - {p.relative_to(raw_dir)} ({p.stat().st_size / 1e6:.2f} MB)")

    # Show detailed inspection for one turbine SCADA file and one Status/Event file per year
    turbine_sample = next((p for p in all_csvs if "Turbine_Data" in p.name), None)
    status_sample = next((p for p in all_csvs if "Status" in p.name or "Event" in p.name), None)
    other_samples = [
        p
        for p in all_csvs
        if "Turbine_Data" not in p.name and "Status" not in p.name and "Event" not in p.name
    ]

    if turbine_sample:
        inspect_csv_summary(turbine_sample, sample_head_lines=True)
    if status_sample:
        inspect_csv_summary(status_sample, sample_head_lines=True)
    for extra in other_samples[:2]:
        inspect_csv_summary(extra, sample_head_lines=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Kelmarsh SCADA dataset from Zenodo.")
    parser.add_argument(
        "--years",
        nargs="+",
        default=DEFAULT_YEARS,
        help="Years to download (default: 2021 2022)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw files",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Skip downloading and inspect already-downloaded files",
    )
    args = parser.parse_args()

    if not args.inspect_only:
        meta = fetch_record_metadata()
        print(
            f"Zenodo Record {ZENODO_RECORD_ID}: {meta['metadata'].get('title')} "
            f"(DOI: {meta.get('doi')}, License: {meta['metadata'].get('license', {}).get('id')})"
        )
        manifest = {f["key"]: f for f in meta.get("files", [])}

        for name in STATIC_FILES:
            if name not in manifest:
                raise KeyError(f"Expected static file {name} not found in Zenodo record.")
            entry = manifest[name]
            expected_md5 = entry["checksum"].split(":")[-1] if "checksum" in entry else None
            download_file(entry["links"]["self"], args.raw_dir / name, expected_md5)

        for year in args.years:
            matches = [
                k for k in manifest if k.startswith(f"Kelmarsh_SCADA_{year}_") and k.endswith(".zip")
            ]
            if not matches:
                raise KeyError(f"No SCADA zip found for year {year} in Zenodo record.")
            zip_key = matches[0]
            entry = manifest[zip_key]
            expected_md5 = entry["checksum"].split(":")[-1] if "checksum" in entry else None
            zip_path = download_file(entry["links"]["self"], args.raw_dir / zip_key, expected_md5)
            extract_zip(zip_path, args.raw_dir / f"scada_{year}")

    inspect_dataset(args.raw_dir)


if __name__ == "__main__":
    main()
