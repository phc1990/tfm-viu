
#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path

from astropy.io import fits
from astropy.time import Time
import astropy.units as u


TIMING_COLUMNS = [
    "start_time_utc",
    "mid_time_utc",
    "end_time_utc",
    "exposure_s",
    "elapsed_s",
    "start_mjd_utc",
    "mid_mjd_utc",
    "end_mjd_utc",
    "end_time_source",
    "fits_timesys",
    "exposure_photometry_s",
    "timing_status",
]


def resolve_fits_path(temp_dir, row):

    obsid = str(row["observation_id"]).strip().zfill(10)
    filt = str(row["filter"]).strip().upper()
    fits_name = row["fits_name"].strip()

    path = temp_dir / obsid / filt / fits_name

    if path.is_file():
        return path

    # Fallback for alternative directory layouts.
    matches = list((temp_dir / obsid).rglob(fits_name))

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            f"Multiple FITS matches: {fits_name}"
        )

    raise FileNotFoundError(fits_name)


def read_fits_timing(fits_path):

    # Same primary HDU used by HDUW and phot.py.
    hdr = fits.getheader(fits_path, ext=0)

    date_obs = hdr.get("DATE-OBS") or hdr.get("DATE_OBS")
    date_end = hdr.get("DATE-END") or hdr.get("DATE_END")

    timesys = str(hdr.get("TIMESYS", "")).strip()

    # DATE-OBS is interpreted as UTC, consistently
    # with the existing Horizons validation script.
    if date_obs:
        t_start = Time(str(date_obs), scale="utc")
    else:
        raise ValueError("DATE-OBS missing")

    exposure = float(hdr["EXPOSURE"])

    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("Invalid EXPOSURE")

    # Prefer the actual end timestamp when available.
    if date_end:
        t_end = Time(str(date_end), scale="utc")
        end_source = "DATE-END"
    else:
        t_end = t_start + exposure * u.s
        end_source = "DATE-OBS+EXPOSURE"

    elapsed = (t_end - t_start).to_value(u.s)

    if elapsed <= 0:
        raise ValueError("Invalid exposure interval")

    t_mid = t_start + (t_end - t_start) / 2

    return {
        "start_time_utc": t_start.utc.isot,
        "mid_time_utc": t_mid.utc.isot,
        "end_time_utc": t_end.utc.isot,
        "exposure_s": exposure,
        "elapsed_s": elapsed,
        "start_mjd_utc": t_start.utc.mjd,
        "mid_mjd_utc": t_mid.utc.mjd,
        "end_mjd_utc": t_end.utc.mjd,
        "end_time_source": end_source,
        "fits_timesys": timesys,
    }


def check_photometry_exposure(row, timing):

    try:
        counts = float(row["net_counts"])
        rate = float(row["count_rate"])

        if rate <= 0:
            return "", "NO_RATE_CHECK"

        inferred_exp = counts / rate

        matches = math.isclose(
            inferred_exp,
            timing["exposure_s"],
            rel_tol=1e-4,
            abs_tol=0.1,
        )

        status = "OK" if matches else "EXPOSURE_MISMATCH"

        return inferred_exp, status

    except (KeyError, ValueError, TypeError):
        return "", "NO_RATE_CHECK"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", type=Path, required=True
    )
    parser.add_argument(
        "--temp", type=Path, default=Path("temp")
    )
    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must differ")

    # with args.input.open(newline="", encoding="utf-8-sig") as f:

    #     reader = csv.DictReader(
    #         line for line in f
    #         if not line.lstrip().startswith("#")
    #         and line.strip()
    #     )

    #     rows = list(reader)
    #     fields = list(reader.fieldnames or [])

    with args.input.open(newline="", encoding="utf-8-sig") as f:

        reader = csv.DictReader(
            line for line in f
            if not line.lstrip().startswith("#")
            and line.strip()
        )

        fields = list(reader.fieldnames or [])
        rows = []
        rejected_rows = []

        for i, row in enumerate(reader, start=1):

            # DictReader stores surplus CSV fields under None.
            extra_fields = row.pop(None, [])

            if extra_fields:

                if any(str(v).strip() for v in extra_fields):
                    print(
                        f"[CSV ERROR] Record {i}: "
                        f"Non-empty extra fields: {extra_fields}"
                    )
                    rejected_rows.append({
                        "record": i,
                        "reason": "NONEMPTY_EXTRA_FIELDS",
                        "row": repr(row),
                        "extra_fields": repr(extra_fields),
                    })
                    continue

                print(
                    f"[CSV FIX] Record {i}: "
                    "Removed empty trailing fields"
                )

            fits_name = (row.get("fits_name") or "").strip()

            if not fits_name.upper().endswith((".FTZ", ".FITS", ".FITS.GZ")):

                print(
                    f"[CSV ERROR] Record {i}: "
                    f"Invalid FITS filename: {fits_name!r}"
                )

                rejected_rows.append({
                    "record": i,
                    "reason": "INVALID_FITS_NAME",
                    "row": repr(row),
                    "extra_fields": repr(extra_fields),
                })
                continue

            rows.append(row)

    if rejected_rows:

        rejected_path = args.output.with_name(
            args.output.stem + "_rejected_rows.csv"
        )

        rejected_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with rejected_path.open(
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "record",
                    "reason",
                    "row",
                    "extra_fields",
                ],
            )

            writer.writeheader()
            writer.writerows(rejected_rows)

        print(
            f"[CSV WARNING] Rejected rows: "
            f"{len(rejected_rows)}"
        )
        print(f"[CSV WARNING] Details: {rejected_path}")


    for col in TIMING_COLUMNS:
        if col not in fields:
            fields.append(col)

    n_ok = 0
    n_fail = 0

    for row in rows:

        for col in TIMING_COLUMNS:
            row[col] = ""

        try:
            path = resolve_fits_path(args.temp, row)
            timing = read_fits_timing(path)

            row.update(timing)

            inferred, status = check_photometry_exposure(
                row, timing
            )

            row["exposure_photometry_s"] = inferred
            row["timing_status"] = status

            print(
                f"[{status}] {row['target_name']} | "
                f"{row['fits_name']} | "
                f"{row['start_time_utc']} | "
                f"{row['exposure_s']:.1f} s"
            )

            n_ok += 1

        except Exception as exc:

            row["timing_status"] = f"ERROR: {exc}"

            print(
                f"[WARN] {row.get('fits_name')}: {exc}"
            )

            n_fail += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Output: {args.output}")
    print(f"Rows: {len(rows)}")
    print(f"Timing extracted: {n_ok}")
    print(f"Failed: {n_fail}")


if __name__ == "__main__":
    main()
