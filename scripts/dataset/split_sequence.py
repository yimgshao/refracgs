"""Split a sequence into standalone, static RefracGS frame datasets.

Usage:
    python scripts/dataset/split_sequence.py SEQUENCE [--output DIRECTORY]

By default the result goes next to SEQUENCE in <sequence_name>_frames/.
Each frame directory uses the original frame number and the layout
produced by scripts/dataset/export_frame.py. Images are copied byte for byte.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


SPLITS = ("train", "test", "val")


def read_split(sequence, split):
    manifest = sequence / f"transforms_{split}.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    frames = metadata.pop("frames")
    if not frames:
        raise ValueError(f"No views in {manifest}")

    by_frame = defaultdict(list)
    for view in frames:
        relative = Path(view["file_path"])
        parts = relative.parts
        if (
            len(parts) != 3
            or parts[0] != "images"
            or not parts[1].isascii()
            or not parts[1].isdecimal()
            or relative.suffix.lower() != ".png"
        ):
            raise ValueError(f"{manifest}: expected images/<frame>/<camera>.png, got {relative}")
        source = sequence / relative
        if not source.is_file():
            raise FileNotFoundError(source)

        static_view = dict(view)
        static_view.pop("time", None)
        static_view["file_path"] = f"./images/{relative.name}"
        by_frame[parts[1]].append((source, static_view))
    return metadata, by_frame


def split_sequence(sequence, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    splits = {split: read_split(sequence, split) for split in SPLITS}
    frame_ids = set(splits["train"][1])
    for split in SPLITS[1:]:
        if set(splits[split][1]) != frame_ids:
            raise ValueError(f"{split} frame numbers differ from train in {sequence}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split-", dir=output.parent) as temporary:
        staged = Path(temporary) / "frames"
        for frame_id in sorted(frame_ids, key=int):
            frame_dir = staged / frame_id
            image_dir = frame_dir / "images"
            image_dir.mkdir(parents=True)
            copied = set()
            for split, (metadata, by_frame) in splits.items():
                views = by_frame[frame_id]
                for source, _ in views:
                    if source not in copied:
                        shutil.copyfile(source, image_dir / source.name)
                        copied.add(source)
                manifest = {**metadata, "frames": [view for _, view in views]}
                (frame_dir / f"transforms_{split}.json").write_text(
                    json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        staged.rename(output)

    print(f"Exported {len(frame_ids)} frame datasets to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path, help="Sequence directory")
    parser.add_argument("--output", type=Path, help="New directory in which to write the frame datasets")
    args = parser.parse_args()

    try:
        sequence = args.sequence.resolve(strict=True)
        output = (args.output or sequence.with_name(f"{sequence.name}_frames")).absolute()
        split_sequence(sequence, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

