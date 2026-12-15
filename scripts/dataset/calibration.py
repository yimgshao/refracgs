"""Calibrate nine pose cameras and export aligned Blender poses and sparse points.

Run from the repository root on the Linux server:
    conda activate refracgs
    python -m pip install pycolmap==3.13.0  # one-time COLMAP dependency
    python scripts/dataset/calibration.py data/case0

Input images come from pose/. calibration.json references previews in pose_rectified/.
calibration.json stores source intrinsics, distortion, and aligned poses for export_frame.py.
export_frame.py generates transforms_train/test/val.json for each exported scene frame.
A successful rerun replaces calibration outputs and removes legacy root-level transforms JSONs.
For the downward-facing 3x3 array, the central camera defines the world origin.
World +Z points upward, opposite the central camera's viewing direction.
Scale remains in COLMAP reconstruction units.
"""

import argparse
import fcntl
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pycolmap


IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
OUTPUTS = (
    "pose_rectified",
    "points3D.ply",
    "calibration.json",
)
LEGACY_OUTPUTS = tuple(f"transforms_{split}.json" for split in ("train", "test", "val"))


def camera_folders(root):
    return {path.name: path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")}


def image_files(folder):
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith(".") and not path.stem.endswith("_mask")
    )


def read_capture(root):
    dry_folders = camera_folders(root / "pose")
    if len(dry_folders) != 9:
        raise ValueError(f"pose/ must contain nine camera folders, found {len(dry_folders)}")

    dry = {}
    for name in sorted(dry_folders):
        dry_files = image_files(dry_folders[name])
        if len(dry_files) != 1:
            raise ValueError(f"{name}: expected exactly one pose image")
        dry[name] = dry_files[0].relative_to(root / "pose").as_posix()
    return dry


def reconstruct(image_root, dry, work):
    database = work / "database.db"
    sparse = work / "sparse"
    sparse.mkdir()
    pycolmap.extract_features(
        database, image_root, image_names=list(dry.values()),
        camera_mode=pycolmap.CameraMode.PER_IMAGE,
        reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"),
        device=pycolmap.Device.cpu,
    )
    pycolmap.match_exhaustive(database, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions(min_model_size=len(dry))
    models = pycolmap.incremental_mapping(database, image_root, sparse, options=options)

    expected = set(dry.values())
    candidates = []
    best_registered = set()
    for model in models.values():
        registered = {model.images[image_id].name for image_id in model.reg_image_ids()}
        if len(registered) > len(best_registered):
            best_registered = registered
        if registered == expected and model.num_points3D() > 0:
            candidates.append(model)
    if not candidates:
        missing = [name for name, filename in dry.items() if filename not in best_registered]
        raise ValueError(
            f"COLMAP failed to reconstruct one sparse model with all nine cameras "
            f"and a nonempty point cloud. Missing from best model: {missing}"
        )
    return max(candidates, key=lambda model: model.num_points3D())


def align_poses(model, dry):
    images = {model.images[image_id].name: model.images[image_id] for image_id in model.reg_image_ids()}
    cameras = {name: model.cameras[images[filename].camera_id] for name, filename in dry.items()}
    blender_poses = {}
    for name, filename in dry.items():
        pose = images[filename].cam_from_world().inverse().matrix().copy()
        # COLMAP camera axes are right/down/forward; Blender uses right/up/back.
        pose[:, 1:3] *= -1
        blender_poses[name] = pose

    # For the 3x3 array, the camera nearest the rig centroid is the middle view.
    centroid = np.mean([pose[:, 3] for pose in blender_poses.values()], axis=0)
    central = min(
        blender_poses, key=lambda name: np.linalg.norm(blender_poses[name][:, 3] - centroid)
    )

    # Use the central Blender camera's frame as the world frame. Its local +Z
    # points opposite its downward viewing direction. Its right and up axes
    # define world +X and +Y.
    reference = blender_poses[central]
    origin = reference[:, 3]
    world_rotation = reference[:, :3].T
    poses = {}
    for name, blender_pose in blender_poses.items():
        pose = np.eye(4)
        pose[:3, :3] = world_rotation @ blender_pose[:, :3]
        pose[:3, 3] = world_rotation @ (blender_pose[:, 3] - origin)
        poses[name] = pose.tolist()
    return central, cameras, poses, world_rotation, origin


def export_calibration(image_root, dry, cameras, poses, central, output):
    sizes = {(camera.width, camera.height) for camera in cameras.values()}
    if len(sizes) != 1:
        raise ValueError("The nine calibration images must have a common resolution")
    width, height = sizes.pop()

    # RefracGS reads only camera_angle_x and assumes square pixels and a centered principal point.
    focal = max(camera.params[0] for camera in cameras.values())
    target = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    for name, camera in cameras.items():
        distortion = np.array([camera.params[3], 0., 0., 0.])
        map_x, map_y = cv2.initUndistortRectifyMap(
            camera.calibration_matrix(), distortion, None, target, (width, height), cv2.CV_32FC1
        )
        relative_folder = Path("pose_rectified") / name
        (output / relative_folder).mkdir(parents=True)
        source = image_root / dry[name]
        pixels = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if pixels is None or pixels.shape[:2] != (height, width):
            raise ValueError(f"Pose image is unreadable or does not match calibration size: {source}")
        rectified = cv2.remap(pixels, map_x, map_y, cv2.INTER_LINEAR)
        relative = relative_folder / f"{source.name}.png"
        if not cv2.imwrite(str(output / relative), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write {output / relative}")

    angle = float(2 * np.arctan(width / (2 * focal)))
    calibration = {
        "version": 1,
        "central_camera": central,
        "width": width,
        "height": height,
        "camera_angle_x": angle,
        "output_intrinsics": target.tolist(),
        "cameras": {
            name: {
                "model": "SIMPLE_RADIAL",
                "rectified_image": f"./pose_rectified/{name}/{Path(dry[name]).name}.png",
                "source_intrinsics": camera.calibration_matrix().tolist(),
                "distortion": [float(camera.params[3]), 0., 0., 0.],
                "transform_matrix": poses[name],
                "split": "test" if name == central else "train",
            }
            for name, camera in cameras.items()
        },
    }
    (output / "calibration.json").write_text(
        json.dumps(calibration, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def export_cloud(model, target, world_rotation, origin):
    with target.open("w", encoding="ascii") as ply:
        ply.write(
            f"ply\nformat ascii 1.0\nelement vertex {model.num_points3D()}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for point in model.points3D.values():
            x, y, z = world_rotation @ (point.xyz - origin)
            r, g, b = point.color
            ply.write(f"{x:.10g} {y:.10g} {z:.10g} {r} {g} {b}\n")


def publish_outputs(work, root):
    backup = work / "previous_outputs"
    backup.mkdir()
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Serialize publishers for the same capture. Closing the descriptor releases the lock.
        fcntl.flock(root_fd, fcntl.LOCK_EX)
        with ExitStack() as rollback:
            for name in OUTPUTS + LEGACY_OUTPUTS:
                destination = root / name
                staged = work / name
                if destination.exists() or destination.is_symlink():
                    previous = destination.rename(backup / name)
                    rollback.callback(previous.rename, destination)
                if name in OUTPUTS:
                    destination = staged.rename(destination)
                    rollback.callback(destination.rename, staged)
            rollback.pop_all()
    finally:
        os.close(root_fd)


def prepare(root):
    dry = read_capture(root)

    # Stage reconstruction and exports on the destination filesystem.
    with TemporaryDirectory(prefix=".calibration-", dir=root) as temporary:
        work = Path(temporary)
        model = reconstruct(root / "pose", dry, work)
        central, cameras, poses, world_rotation, origin = align_poses(model, dry)
        print(f"Held-out camera: {central}", flush=True)
        export_calibration(root / "pose", dry, cameras, poses, central, work)
        export_cloud(model, work / "points3D.ply", world_rotation, origin)
        publish_outputs(work, root)

    print(
        f"Saved calibration.json, {len(cameras)} rectified pose images, "
        f"and {model.num_points3D()} sparse points to {root}"
    )


def main():
    parser = argparse.ArgumentParser(description="Calibrate nine cameras and export calibration.json, previews and sparse points")
    parser.add_argument("capture", type=Path, help="Capture root containing pose/")
    args = parser.parse_args()
    try:
        prepare(args.capture.resolve())
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
