"""Launch a detached, sequential RefracGS training job for split frame datasets."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "apps/refracgs_synthetic_30view.yaml"
SPLITS = ("train", "test", "val")


def find_frames(directory):
    frames = sorted(
        (path for path in directory.iterdir() if path.is_dir() and re.fullmatch(r"[0-9]+", path.name)),
        key=lambda path: (int(path.name), path.name),
    )
    if not frames:
        raise ValueError(f"No numbered frame directories in {directory}")
    for frame in frames:
        for split in SPLITS:
            manifest = frame / f"transforms_{split}.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"Missing dataset manifest: {manifest}")
    return frames


def run_frames(frames, config_name, overrides, log_dir):
    out_dir = ROOT / "runs" / log_dir.name
    failed = []
    for index, frame in enumerate(frames, start=1):
        frame_log = log_dir / f"frame_{frame.name}.log"
        command = [
            sys.executable, "-u", str(ROOT / "train.py"),
            "--config-name", config_name,
            "with_gui=false",
            "viewer.enabled=false",
            f"path={json.dumps(str(frame), ensure_ascii=False)}",
            f"out_dir={json.dumps(str(out_dir), ensure_ascii=False)}",
            f"experiment_name=frame_{frame.name}",
            *overrides,
        ]
        print(f"[{index}/{len(frames)}] Starting frame {frame.name}: {frame_log}", flush=True)
        with frame_log.open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"Frame {frame.name} completed.", flush=True)
        else:
            failed.append(frame.name)
            print(f"Frame {frame.name} failed with exit code {result.returncode}.", flush=True)

    print(f"Finished: {len(frames) - len(failed)}/{len(frames)} frames succeeded.", flush=True)
    if failed:
        print(f"Failed frames: {', '.join(failed)}", flush=True)
    return int(bool(failed))


def launch(nohup, directory, config_name, overrides):
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", directory.name)[:60]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = Path(mkdtemp(prefix=f"{label}_{timestamp}_", dir=logs))
    batch_log = log_dir / "batch.log"
    command = [
        nohup, sys.executable, "-u", str(Path(__file__).resolve()),
        str(directory), "--config-name", config_name, "--worker-log-dir", str(log_dir), "--", *overrides,
    ]
    with batch_log.open("x", encoding="utf-8") as log:
        worker = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Started background job (PID {worker.pid})")
    print(f"Batch log: {batch_log}")
    print(f"Frame logs: {log_dir}/frame_<number>.log")
    print(f"Training output: {ROOT / 'runs' / log_dir.name}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass extra train.py options or Hydra overrides after --, e.g. -- n_iterations=500.",
    )
    parser.add_argument("directory", type=Path, help="Directory containing numbered frame datasets")
    parser.add_argument("--config-name", default=DEFAULT_CONFIG, help=f"Hydra config (default: {DEFAULT_CONFIG})")
    parser.add_argument("--worker-log-dir", type=Path, help=argparse.SUPPRESS)
    argv = sys.argv[1:]
    if "--" in argv:
        separator = argv.index("--")
        argv, overrides = argv[:separator], argv[separator + 1:]
    else:
        overrides = []
    args = parser.parse_args(argv)
    for override in overrides:
        key = override.lstrip("+~").partition("=")[0]
        if key in {"path", "out_dir", "experiment_name"}:
            parser.error(f"{key} is assigned separately for each frame")

    try:
        directory = args.directory.resolve(strict=True)
        frames = find_frames(directory)
        if args.worker_log_dir is not None:
            return run_frames(frames, args.config_name, overrides, args.worker_log_dir)

        config_path = ROOT / "configs" / args.config_name
        if not config_path.is_file() and not config_path.with_suffix(".yaml").is_file():
            raise FileNotFoundError(f"Config does not exist: {config_path}")
        nohup = shutil.which("nohup")
        if nohup is None:
            raise FileNotFoundError("Could not find nohup on PATH")
        launch(nohup, directory, args.config_name, overrides)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

