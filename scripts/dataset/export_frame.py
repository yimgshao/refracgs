"""Export one synchronized wet frame using calibration.py results.

Run from the repository root on the Linux server:
    conda activate refracgs
    python scripts/dataset/calibration.py data/case0  # generate calibration.json once
    python scripts/dataset/export_frame.py data/case0 335 --match-mode suffix --downsample 2
    python scripts/dataset/export_frame.py data/case0 1 --match-mode order --downsample 2 --denoise

Reads intrinsics, distortion, Blender poses and splits directly from calibration.json.
With --match-mode suffix (default), frame is the nonnegative number at the end of
the filename stem. For example, 335 matches Pic_2026_11_10_200806_335.bmp.
Leading zeros are ignored. Each camera must contain exactly one matching image.
With --match-mode order, frame is the 1-based index in each camera folder's
supported image files, sorted by full filename in ascending lexicographic order.
The output directory uses the input number in both modes. Rerunning with the
same number replaces that directory, including when the matching mode changes.
Outputs go to <capture>/<frame_number>/images/<camera>.png and transforms_train/test/val.json.
The outer eight cameras form train; the central camera forms identical test/val.
Images use calibrated undistortion and shared centered pinhole intrinsics.
--downsample 2 (default) halves width and height; 1 keeps full resolution.
The positive integer divisor sets output dimensions to width//divisor and height//divisor.
Rectification and area downsampling use intrinsics adjusted to the actual dimensions.
JSONs contain the output dimensions and intrinsics. Poses stay in the calibrated world frame.
--denoise enables light color NLM denoising before undistortion and downsampling.
Denoising is disabled by default; NLM uses h=3, hColor=3, patch=7 and search=21.
A successful rerun replaces the frame output directory.
"""

import argparse
from pathlib import Path

if __package__:
    from . import utils
else:
    import utils


def find_frame_images(root, cameras, frame_id, match_mode="suffix"):
    if match_mode not in {"suffix", "order"}:
        raise ValueError("Matching mode must be suffix or order")
    if not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("Frame number must be a nonnegative integer")
    if match_mode == "order" and frame_id < 1:
        raise ValueError("Order mode uses 1-based indices; frame must be at least 1")

    sources, errors = {}, []
    for name in sorted(cameras):
        images = utils.list_camera_images(root, name)
        if match_mode == "order":
            if frame_id > len(images):
                errors.append(f"  {name}: requested image {frame_id}, only {len(images)} images available")
            else:
                sources[name] = images[frame_id - 1]
            continue

        matches = []
        for path in images:
            if utils.filename_frame_id(path) == frame_id:
                matches.append(path)
        if len(matches) != 1:
            errors.append(f"  {name}: {len(matches)} matches")
        else:
            sources[name] = matches[0]
    if errors:
        raise ValueError(
            f"Cannot select frame {frame_id} with {match_mode} matching.\n" + "\n".join(errors)
        )
    return sources


def export_images(calibration, sources, output, downsample=2, denoise=False):
    geometry = utils.output_geometry(calibration, downsample)
    (output / "images").mkdir()
    train, test = [], []
    for name, source in sources.items():
        camera = calibration["cameras"][name]
        relative = Path("images") / f"{name}.png"
        utils.export_camera_images(calibration, camera, [(source, output / relative)], geometry, denoise)
        frames = test if camera["split"] == "test" else train
        frames.append({
            "file_path": f"./{relative.as_posix()}",
            "transform_matrix": camera["transform_matrix"],
        })
    utils.write_transforms(output, geometry[0], train, test)


def export_frame(root, frame_id, match_mode="suffix", downsample=2, denoise=False):
    calibration = utils.load_calibration(root)
    sources = find_frame_images(root, calibration["cameras"], frame_id, match_mode)
    destination = root / str(frame_id)
    with utils.staged_output(destination) as staged:
        export_images(calibration, sources, staged, downsample, denoise)
    print(f"Saved 8 train images and 1 shared test/val image to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="Capture root with calibration.json and scene/")
    parser.add_argument("frame", type=int, help="Numeric filename suffix or 1-based image index")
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
        export_frame(args.capture.resolve(), args.frame, args.match_mode, args.downsample, args.denoise)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
