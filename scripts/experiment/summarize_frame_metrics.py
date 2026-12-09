"""Average the final test metrics in a run_frames.py batch log directory."""

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re


METRICS = ("mean_psnr", "mean_ssim", "mean_lpips")
FRAME_LOG = re.compile(r"frame_([0-9]+)\.log")
TEST_TITLE = re.compile(r"Test Metrics\s*-\s*Step\s+[0-9]+")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def read_test_metrics(path):
    lines = ANSI_ESCAPE.sub("", path.read_text(encoding="utf-8")).splitlines()
    sections = [index for index, line in enumerate(lines) if TEST_TITLE.search(line)]
    if not sections:
        raise ValueError("final Test Metrics table is missing")

    columns = None
    for line in lines[sections[-1] + 1:]:
        line = line.strip()
        if line.startswith("┃"):
            columns = [name.strip() for name in line.strip("┃").split("┃")]
        elif line.startswith("│") and columns and all(name in columns for name in METRICS):
            values = [value.strip() for value in line.strip("│").split("│")]
            if len(values) != len(columns):
                break
            try:
                metrics = tuple(Decimal(values[columns.index(name)]) for name in METRICS)
            except InvalidOperation:
                break
            if all(value.is_finite() for value in metrics):
                return metrics
            break
        elif line.startswith("└") or TEST_TITLE.search(line):
            break
    raise ValueError("final Test Metrics table is incomplete or has invalid values")


def summarize(directory):
    logs = {}
    for path in directory.iterdir():
        match = FRAME_LOG.fullmatch(path.name)
        if match and path.is_file():
            frame = int(match[1])
            if frame in logs:
                raise ValueError(f"Duplicate log for frame {frame}: {logs[frame].name}, {path.name}")
            logs[frame] = path
    if not logs:
        raise ValueError(f"No frame_<number>.log files in {directory}")

    batch_log = directory / "batch.log"
    if batch_log.is_file():
        batch = batch_log.read_text(encoding="utf-8")
        summary = re.search(r"^Finished: ([0-9]+)/([0-9]+) frames succeeded\.$", batch, re.MULTILINE)
        if not summary:
            raise ValueError(f"Batch has no completion summary: {batch_log}")
        succeeded, total = map(int, summary.groups())
        completed = {int(frame) for frame in re.findall(r"^Frame ([0-9]+) completed\.$", batch, re.MULTILINE)}
        if succeeded != total or len(completed) != total or completed != logs.keys():
            raise ValueError(
                f"Expected {total} successful frames, found {succeeded} successes and {len(logs)} frame logs. "
                f"See {batch_log}"
            )

    results = []
    errors = []
    for frame, path in sorted(logs.items()):
        try:
            results.append((frame, *read_test_metrics(path)))
        except ValueError as error:
            errors.append(f"{path.name}: {error}")
    if errors:
        raise ValueError("\n".join(errors))

    print(f"{'Frame':>8} {'PSNR (dB)':>11} {'SSIM':>9} {'LPIPS':>9}")
    for frame, psnr, ssim, lpips in results:
        print(f"{frame:>8} {psnr:>11.3f} {ssim:>9.3f} {lpips:>9.3f}")
    count = len(results)
    psnr, ssim, lpips = (sum(values) / count for values in zip(*(row[1:] for row in results)))
    print(f"{'Mean':>8} {psnr:>11.6f} {ssim:>9.6f} {lpips:>9.6f}  ({count} frames)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Directory containing the frame_<number>.log files")
    args = parser.parse_args()
    try:
        summarize(args.log_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

