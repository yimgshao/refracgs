"""Export synchronized wet frames as one D-NeRF dataset.

Run from the repository root after generating calibration.json:
    conda activate refracgs
    python scripts/dataset/export_sequence.py data/case0 335 345
    python scripts/dataset/export_sequence.py data/case0 1 10 --match-mode order --denoise

Both bounds are inclusive. Every frame must exist for all nine cameras.
The output is <capture>/sequence_<start>_<end>/, with PNGs in images/<frame>/.
A successful rerun replaces that directory, including when the matching mode changes.
The eight outer cameras form train and the central camera forms identical test/val.
Every view of a synchronized frame shares its time in [0, 1].
A single-frame sequence has time 0.
"""

import argparse
from pathlib import Path

if __package__:
    from . import utils
else:
    import utils


def select_sequence_images(root, cameras, start, end, match_mode):
    sources = {}
    for name in sorted(cameras):
        images = utils.list_camera_images(root, name)
        if match_mode == "order":
            if end > len(images):
                raise ValueError(f"{name}: requested image {end}, only {len(images)} images available")
            sources[name] = images[start - 1:end]
            continue

        matches = {}
        for image in images:
            frame_id = utils.filename_frame_id(image)
            if frame_id is None or frame_id < start or frame_id > end:
                continue
            if frame_id in matches:
                raise ValueError(f"{name}: multiple images match frame {frame_id}")
            matches[frame_id] = image
        try:
            sources[name] = [matches[frame_id] for frame_id in range(start, end + 1)]
        except KeyError as error:
            raise ValueError(f"{name}: no image matches frame {error.args[0]}") from error
    return sources


def export_sequence(root, start, end, match_mode="suffix", downsample=2, denoise=False):
    if match_mode not in {"suffix", "order"}:
        raise ValueError("Matching mode must be suffix or order")
    minimum = 1 if match_mode == "order" else 0
    if not minimum <= start <= end:
        raise ValueError(f"{match_mode} mode requires {minimum} <= start <= end")

    calibration = utils.load_calibration(root)
    cameras = calibration["cameras"]
    sources = select_sequence_images(root, cameras, start, end, match_mode)
    geometry = utils.output_geometry(calibration, downsample)
    destination = root / f"sequence_{start}_{end}"

    span = max(end - start, 1)
    with utils.staged_output(destination) as staged:
        image_dirs = [Path("images") / str(frame_id) for frame_id in range(start, end + 1)]
        for image_dir in image_dirs:
            (staged / image_dir).mkdir(parents=True)

        train, test = [], []
        for name, images in sources.items():
            camera = cameras[name]
            frames = test if camera["split"] == "test" else train
            camera_images = []
            for offset, (image_dir, source) in enumerate(zip(image_dirs, images)):
                relative = image_dir / f"{name}.png"
                camera_images.append((source, staged / relative))
                frames.append({
                    "file_path": f"./{relative.as_posix()}",
                    "transform_matrix": camera["transform_matrix"],
                    "time": offset / span,
                })
            # D-NeRF expects RGBA, and the captured images are fully opaque.
            utils.export_camera_images(calibration, camera, camera_images, geometry, denoise, rgba=True)

        for frames in (train, test):
            frames.sort(key=lambda frame: frame["time"])
        utils.write_transforms(staged, geometry[0], train, test)

    print(f"Saved {len(train)} train images and {len(test)} shared test/val images to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="Capture root with calibration.json and scene/")
    parser.add_argument("start", type=int, help="First frame suffix or 1-based image index")
    parser.add_argument("end", type=int, help="Last frame suffix or 1-based image index (inclusive)")
    parser.add_argument(
        "--match-mode", choices=("suffix", "order"), default="suffix",
        help="suffix: final filename number (default); order: 1-based index after filename sorting",
    )
    parser.add_argument(
        "--downsample", type=int, default=2,
        help="Positive width/height divisor (default: 2, half resolution; 1: full resolution)",
    )
    parser.add_argument(
        "--denoise", action="store_true",
        help="Enable light color NLM denoising before undistortion and downsampling (default: off)",
    )
    args = parser.parse_args()
    try:
        export_sequence(args.capture.resolve(), args.start, args.end, args.match_mode, args.downsample, args.denoise)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
