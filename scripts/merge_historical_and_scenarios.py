"""Merge historical and scenario annual NetCDF files into a single time series.

Scans ``annual_*.nc`` files matching a configured regex, detects the annual
dimension (``year`` or ``time``), concatenates matching historical and
scenario records, removes duplicate years, attaches provenance metadata, and
writes a compressed NetCDF output under Snakemake execution.
"""

from pathlib import Path
import re
import numpy as np
import xarray as xr


def parse_annual_filename(path: Path, file_re: re.Pattern):
    """Parse metadata from an annual NetCDF filename using ``file_re``.

    Args:
        path: File path whose ``name`` is matched against ``file_re``.
        file_re: Compiled regular expression with four capture groups:
            aggregation, variable label, start year, and end year.

    Returns:
        Dictionary of parsed file metadata and ``key`` tuple, or ``None`` if
        ``path.name`` does not match ``file_re``.
    """
    m = file_re.match(path.name)
    if not m:
        return None
    return {
        "path": path,
        "aggregation": m.group(1),
        "variable_label": m.group(2),
        "start_year": int(m.group(3)),
        "end_year": int(m.group(4)),
        "key": (m.group(1), m.group(2)),
    }


def scan_annual_files(folder: Path, file_re: re.Pattern):
    """Scan a directory for ``annual_*.nc`` files matching ``file_re``.

    Args:
        folder: Directory to search for annual NetCDF files.
        file_re: Compiled regular expression forwarded to
            :func:`parse_annual_filename`.

    Returns:
        List of parsed file record dictionaries (empty if ``folder`` does not
        exist).
    """
    if not folder.exists():
        return []
    records = []
    for p in sorted(folder.glob("annual_*.nc")):
        rec = parse_annual_filename(p, file_re=file_re)
        if rec is not None:
            records.append(rec)
    return records


def detect_annual_dim(ds: xr.Dataset) -> str:
    """Identify the annual dimension or coordinate name in a Dataset.

    Args:
        ds: Input ``xarray.Dataset`` to inspect.

    Returns:
        ``"year"`` if present in dims or coords, otherwise ``"time"``.

    Raises:
        ValueError: If neither ``"year"`` nor ``"time"`` is present.
    """
    if "year" in ds.dims or "year" in ds.coords:
        return "year"
    if "time" in ds.dims or "time" in ds.coords:
        return "time"
    raise ValueError("❌ Neither 'year' nor 'time' dimension found in dataset.")


def open_and_prepare(path: Path) -> xr.Dataset:
    """Open, validate, load into memory, and annotate an annual NetCDF file.

    Args:
        path: Path to the NetCDF file to read.

    Returns:
        Loaded ``xarray.Dataset`` with ``source_file`` set in ``attrs``.

    Raises:
        ValueError: If the dataset contains no data variables or lacks an
            annual dimension.
    """
    ds = xr.open_dataset(path, decode_times=True)
    if len(ds.data_vars) == 0:
        ds.close()
        raise ValueError(f"❌ No data variables in: {path}")
    detect_annual_dim(ds)
    ds = ds.load()
    ds.attrs = dict(ds.attrs)
    ds.attrs["source_file"] = path.name
    return ds


def sort_and_remove_duplicate_years(ds: xr.Dataset) -> xr.Dataset:
    """Sort an annual Dataset along its annual axis and drop duplicate entries.

    Args:
        ds: Input ``xarray.Dataset`` containing a ``"year"`` or ``"time"``
            coordinate.

    Returns:
        Deduplicated ``xarray.Dataset`` sorted ascending along the annual
        dimension.
    """
    annual_dim = detect_annual_dim(ds)
    ds = ds.sortby(annual_dim)
    values = ds[annual_dim].values
    _, unique_idx = np.unique(values, return_index=True)
    unique_idx = np.sort(unique_idx)
    return ds.isel({annual_dim: unique_idx})


def merge_file_records(records):
    """Concatenate and deduplicate annual Datasets described by ``records``.

    Sorts records by ``(start_year, end_year)``, opens and loads each file,
    concatenates with outer alignment along the annual dimension, removes
    duplicate years, and closes all intermediate datasets.

    Args:
        records: Non-empty sequence of record dicts produced by
            :func:`parse_annual_filename`.

    Returns:
        Merged, sorted, deduplicated ``xarray.Dataset``.
    """
    records = sorted(records, key=lambda r: (r["start_year"], r["end_year"]))
    datasets = []
    try:
        for rec in records:
            ds = open_and_prepare(rec["path"])
            datasets.append(ds)
        annual_dim = detect_annual_dim(datasets[0])
        merged = xr.concat(
            datasets, dim=annual_dim, coords="minimal", compat="override", join="outer"
        )
        return sort_and_remove_duplicate_years(merged)
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def main():
    """Execute the Snakemake merge rule for historical and scenario annual files.

    Raises:
        FileNotFoundError: If no scenario annual records match the wildcard
            ``(agg_type, variable)`` key.
    """
    cfg = snakemake.config

    scenario = snakemake.wildcards.scenario
    aggregation = snakemake.wildcards.agg_type
    variable_label = snakemake.wildcards.variable
    file_re = re.compile(str(cfg["annual_file_regex"]))

    # Correctly point to the scenario subfolder where annual files live
    scenario_dir = Path(snakemake.params.scenario_dir) / scenario
    hist_dir = Path(snakemake.params.hist_dir)
    out_path = Path(snakemake.output.final_nc)

    # ... rest of the script stays exactly the same ...

    print(
        f"\n🌍 Merging historical + scenario for {scenario} [{aggregation}_{variable_label}]..."
    )

    hist_records = scan_annual_files(hist_dir, file_re=file_re)
    hist_by_key = {rec["key"]: [] for rec in hist_records}
    for rec in hist_records:
        hist_by_key[rec["key"]].append(rec)

    scenario_records = scan_annual_files(scenario_dir, file_re=file_re)
    scen_by_key = {}
    for rec in scenario_records:
        scen_by_key.setdefault(rec["key"], []).append(rec)

    key = (aggregation, variable_label)
    scen_recs = scen_by_key.get(key, [])
    if not scen_recs:
        raise FileNotFoundError(
            f"❌ No annual records found for {key} in {scenario_dir}"
        )

    combined_records = hist_by_key.get(key, []) + scen_recs
    combined_records = sorted(
        combined_records, key=lambda r: (r["start_year"], r["end_year"])
    )

    merged = merge_file_records(combined_records)

    start_year = min(r["start_year"] for r in combined_records)
    end_year = max(r["end_year"] for r in combined_records)

    merged.attrs["scenario"] = scenario
    merged.attrs["periods"] = "_".join(
        [f"{r['start_year']}-{r['end_year']}" for r in combined_records]
    )
    merged.attrs["filename_period"] = f"{start_year}-{end_year}"

    encoding = {var: {"zlib": True, "complevel": 4} for var in merged.data_vars}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_netcdf(out_path, encoding=encoding)
    merged.close()

    print(f"✅ Saved final merged file: {out_path}")


if __name__ == "__main__":
    main()
