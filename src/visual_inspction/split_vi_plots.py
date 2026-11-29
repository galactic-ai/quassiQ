#!/usr/bin/env python3
"""Build viewer-ready spectra and diagnostics from the original quassiQ VI PNGs."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image


PLOT_NAME = re.compile(r"(\d+)_obs_(all_obs|\d{8}(?:_\d{8})?)\.png", re.IGNORECASE)
# Pixel coordinates on the example 2048 × 1280 figure. Scale to the source size.
REFERENCE_WIDTH, REFERENCE_HEIGHT = 2048, 1280
# Axis frame positions used to verify the layout before writing crops.
COLUMN_FRAMES = ((60, 480), (575, 990), (1085, 1500), (1600, 2010))
ROW_FRAMES = ((22, 234), (273, 485), (525, 737), (776, 988), (1028, 1240))
SPECTRA_AXES = ((0, 0), (0, 1), (1, 0), (1, 1))
COMMON_DIAGNOSTICS = ((2, 0), (2, 2), (3, 2))
PAIR_DIAGNOSTICS = ((0, 2), (0, 3), (1, 2), (1, 3), (4, 2), (4, 3))
ALL_OBS_COLUMNS = ((80, 640), (770, 1310), (1450, 1990))
ALL_OBS_ROWS = ((30, 320), (373, 664), (716, 1007), (1060, 1350))
ALL_OBS_DIAGNOSTICS = ((2, 0), (2, 2), (3, 2))


def stack_rows(rows, padding):
    width = max(row.width for row in rows)
    height = sum(row.height for row in rows) + padding * (len(rows) - 1)
    figure = Image.new("RGB", (width, height), "white")
    top = 0
    for row in rows:
        figure.paste(row, ((width - row.width) // 2, top))
        top += row.height + padding
    return figure


def combine_panels(panels, padding):
    width = sum(panel.width for panel in panels) + padding * (len(panels) - 1)
    row = Image.new("RGB", (width, max(panel.height for panel in panels)), "white")
    left = 0
    for panel in panels:
        row.paste(panel, (left, 0))
        left += panel.width + padding
    return row


def has_frames(gray, x, y, column_frames, row_frames, required):
    pixels = gray.load()
    for row, col in required:
        left, right = column_frames[col]
        columns = [x(left + step * (right - left) / 32) for step in range(33)]
        for spine in row_frames[row]:
            if not any(
                sum(pixels[column, line] < 180 for column in columns) >= 28
                for line in range(max(0, y(spine - 12)), min(gray.height, y(spine + 12) + 1))
            ):
                return False
    return True


def split_all_observations(source, gray):
    """Recognize the three-column All observations layout before cropping it."""
    def x(value):
        return round(source.width * value / 2048)

    def y(value):
        return round(source.height * value / 1706)

    def crop(left, top, right, bottom):
        return source.crop((x(left), y(top), x(right), y(bottom)))

    required = SPECTRA_AXES + ALL_OBS_DIAGNOSTICS
    if not has_frames(gray, x, y, ALL_OBS_COLUMNS, ALL_OBS_ROWS, required):
        return None

    spectra = Image.new("RGB", (x(1360), y(708)), "white")
    spectra.paste(crop(0, 0, 1360, 693))
    # Keep the wavelength label without taking the next panel's title.
    spectra.paste(crop(850, 693, 1260, 708), (x(850), y(693)))
    padding = max(1, y(8))
    top_row = combine_panels([crop(0, 693, 704, 1052), crop(1358, 693, 2048, 1038)], padding)
    diagnostics = stack_rows([top_row, crop(1296, 1038, 2048, 1400)], padding)
    return spectra, diagnostics


def split_by_frames(source, gray, is_pair):
    """Find shifted axis frames in the current grid or the older 4×3 grid."""
    width, height = source.size
    pixels = gray.load()
    layouts = [
        (5, 4, COMMON_DIAGNOSTICS, PAIR_DIAGNOSTICS),
        (4, 3, ((2, 0), (2, 2)), ((0, 2), (1, 2), (3, 2))),
    ]
    if not is_pair:
        layouts.insert(0, (5, 3, ALL_OBS_DIAGNOSTICS, ()))
    for row_count, column_count, common, pair in layouts:
        cell_width = width / column_count
        cell_height = height / row_count
        required = SPECTRA_AXES + common + (pair if is_pair else ())
        panels = {}
        for row, col in required:
            columns = [round((col + 0.25 + step * 0.58 / 20) * cell_width) for step in range(21)]
            row_top = round(row * cell_height)
            row_bottom = min(height, round((row + 1.04) * cell_height))
            spines = [
                line for line in range(row_top, row_bottom)
                if sum(pixels[column, line] < 180 for column in columns) >= 19
            ]
            if not spines or spines[-1] - spines[0] < cell_height * 0.5:
                break
            # Keep titles, tick labels and wavelength labels around the detected frame.
            top = max(row_top, spines[0] - round(cell_height * 0.09))
            bottom = min(row_bottom, spines[-1] + round(cell_height * 0.14))
            left = round(col * cell_width)
            right = round((col + 1) * cell_width)
            panels[row, col] = source.crop((left, top, right, bottom))
        if len(panels) != len(required):
            continue
        pad = max(1, height // 160)
        spectra = stack_rows([combine_panels([panels[row, 0], panels[row, 1]], pad) for row in range(2)], pad)
        diagnostic_rows = []
        for row in range(row_count):
            cells = [panels[row, col] for r, col in (*common, *pair) if r == row and (r, col) in panels]
            if cells:
                diagnostic_rows.append(combine_panels(cells, pad))
        return spectra, stack_rows(diagnostic_rows, pad)
    raise ValueError("Could not locate the spectra and diagnostic panels in the supported layouts")


def split_figure(source, is_pair):
    """Return the two figures at native pixel resolution."""
    width, height = source.size
    if width < 320 or height < 240:
        raise ValueError("Source PNG is too small to identify and split the plot panels")

    def x(value):
        return round(width * value / REFERENCE_WIDTH)

    def y(value):
        return round(height * value / REFERENCE_HEIGHT)

    def crop(left, top, right, bottom):
        return source.crop((x(left), y(top), x(right), y(bottom)))

    gray = source.convert("L")
    if not is_pair:
        all_obs = split_all_observations(source, gray)
        if all_obs is not None:
            return all_obs
    required_axes = SPECTRA_AXES + COMMON_DIAGNOSTICS
    if is_pair:
        required_axes += PAIR_DIAGNOSTICS
    if not has_frames(gray, x, y, COLUMN_FRAMES, ROW_FRAMES, required_axes):
        return split_by_frames(source, gray, is_pair)

    spectra = Image.new("RGB", (x(1024), y(522)), "white")
    spectra.paste(crop(0, 0, 1024, 502))
    # Below the second row, the right xlabel overlaps the next title vertically.
    spectra.paste(crop(640, 502, 1024, 522), (x(640), y(502)))

    overlay = crop(0, 502, 560, 770)
    post_weights = crop(960, 502, 1620, 756)
    overlay_and_weights = Image.new("RGB", (overlay.width + post_weights.width, overlay.height), "white")
    overlay_and_weights.paste(overlay)
    overlay_and_weights.paste(post_weights, (overlay.width, 0))
    rows = [overlay_and_weights, crop(960, 756, 1620, 1009)]
    if is_pair:
        rows = [
            crop(1024, 0, 2048, 255),        # Reconstruction N sigma
            crop(1024, 255, 2048, 502),      # Coarse N sigma
            crop(1024, 1009, 2048, 1280),    # Original N sigma
            *rows,
        ]

    return spectra, stack_rows(rows, max(1, y(8)))


def save_png(figure, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        figure.save(temp_path, format="PNG", compress_level=3)
        temp_path.chmod(0o644)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)


def process_plot(item, output, overwrite):
    source, target, observation = item
    name = f"{target}_obs_{observation}.png"
    spectra_path = output / "spectra" / target / name
    diagnostics_path = output / "diagnostics" / target / name
    if not overwrite and spectra_path.is_file() and diagnostics_path.is_file():
        return "skipped", None
    try:
        with Image.open(source) as img:
            rgba = img.convert("RGBA")
            white = Image.new("RGB", img.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
        try:
            spectra, diagnostics = split_figure(white, is_pair="_" in observation and observation != "all_obs")
        except ValueError as error:
            # Keep the original visible when its panel boundaries cannot be identified.
            save_png(white, spectra_path)
            return "composite", f"{source}: {error}. Kept the full original plot."
        save_png(spectra, spectra_path)
        save_png(diagnostics, diagnostics_path)
    except (OSError, ValueError) as error:
        return "failed", f"{source}: {error}"
    return "written", None


def read_targets(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.DictReader(handle)
        if "TARGETID" not in (rows.fieldnames or []):
            raise ValueError(f"{csv_path} needs a TARGETID column.")
        targets = {(row["TARGETID"] or "").strip() for row in rows}
    if not targets or any(not re.fullmatch(r"\d+", target) for target in targets):
        raise ValueError(f"{csv_path} must contain exact TARGETIDs as integers.")
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", type=Path, required=True, help="Root of the existing VI PNGs")
    parser.add_argument("--out-dir", type=Path, required=True, help="Separate output root")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target-id", help="Process one TARGETID")
    selection.add_argument("--targets-csv", type=Path, help="Process TARGETIDs listed in a CSV")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing split plots")
    args = parser.parse_args()
    source = args.plots.resolve()
    output = args.out_dir.resolve()
    if not source.is_dir():
        parser.error(f"Input plot directory does not exist: {source}")
    if output == source or source in output.parents:
        parser.error("Choose an output directory outside the input plot directory.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.target_id and not re.fullmatch(r"\d+", args.target_id):
        parser.error("--target-id must be an integer.")
    try:
        targets = read_targets(args.targets_csv) if args.targets_csv else {args.target_id} if args.target_id else None
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    plots = {}
    for path in source.rglob("*"):
        match = PLOT_NAME.fullmatch(path.name)
        if not match or not path.is_file():
            continue
        target, observation = match.groups()
        if targets is not None and target not in targets:
            continue
        key = target, observation.lower()
        if key in plots:
            parser.error(f"Duplicate observation for {target} ({observation}): {plots[key]} and {path}")
        plots[key] = path
    if not plots:
        parser.error(f"No matching TARGETID_obs_*.png plots under {source}.")
    missing = sorted((targets or set()) - {target for target, _ in plots})
    if missing:
        print("Requested TARGETIDs with no PNGs:", ", ".join(missing), flush=True)

    print(f"Processing {len(plots):,} observation PNGs with {args.workers} worker(s).", flush=True)
    items = ((path, target, observation) for (target, observation), path in sorted(plots.items()))
    counts = {"written": 0, "composite": 0, "skipped": 0, "failed": 0}
    run = partial(process_plot, output=output, overwrite=args.overwrite)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (status, error) in enumerate(pool.map(run, items, chunksize=4), 1):
            counts[status] += 1
            if error:
                print(error, flush=True)
            if index % 250 == 0:
                print(f"Processed {index:,}/{len(plots):,} PNGs", flush=True)
    print(
        f"Observations: {counts['written']:,} split, {counts['composite']:,} kept as full plots, "
        f"{counts['skipped']:,} skipped, {counts['failed']:,} failed."
    )
    return int(bool(counts["failed"] or missing))


if __name__ == "__main__":
    raise SystemExit(main())
