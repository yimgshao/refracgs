"""Convert MVviewer binary COLMAP calibration and wet images to project NeRF format.

Run in the refracgs conda environment. Start with --inspect. Distinct dry/wet
names require --mapping JSON or explicit --pair-by-order (same capture order).
World +Z is opposite the central camera viewing direction, NOT its image-up.
The central camera must actually point vertically down for this to be gravity.
Default origin is that camera center; neither ground height nor metric scale
can be recovered from this direction constraint. See --origin and --scale.
"""
import argparse
import json
import re
import struct
from pathlib import Path

import cv2
import numpy as np

# COLMAP camera model id -> (name, parameter count). Unsupported models fail early.
MODELS = {0: ('SIMPLE_PINHOLE', 3), 1: ('PINHOLE', 4),
          2: ('SIMPLE_RADIAL', 4), 3: ('RADIAL', 5), 4: ('OPENCV', 8),
          5: ('OPENCV_FISHEYE', 8), 6: ('FULL_OPENCV', 12),
          8: ('SIMPLE_RADIAL_FISHEYE', 4), 9: ('RADIAL_FISHEYE', 5)}
EXTENSIONS = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}


def unpack(f, fmt):
    size = struct.calcsize('<' + fmt)
    data = f.read(size)
    if len(data) != size:
        raise ValueError('Truncated COLMAP binary file')
    return struct.unpack('<' + fmt, data)


def natural_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', name)]


def quaternion_rotation(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Invalid camera quaternion')
    w, x, y, z = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def read_model(folder):
    cameras, images = {}, []
    with (folder / 'cameras.bin').open('rb') as f:
        for _ in range(unpack(f, 'Q')[0]):
            cid, model, w, h = unpack(f, 'iiQQ')
            if model not in MODELS:
                raise ValueError(f'Unsupported COLMAP camera model id {model}')
            params = unpack(f, 'd' * MODELS[model][1])
            cameras[cid] = {'model': MODELS[model][0], 'width': w,
                            'height': h, 'params': list(params)}
    with (folder / 'images.bin').open('rb') as f:
        for _ in range(unpack(f, 'Q')[0]):
            values = unpack(f, 'idddddddi')
            name_bytes = bytearray()
            while True:
                char = f.read(1)
                if not char:
                    raise ValueError('Truncated COLMAP image name')
                if char == b'\0':
                    break
                name_bytes.extend(char)
            f.seek(24 * unpack(f, 'Q')[0], 1)  # x, y, point3D_id
            rotation = quaternion_rotation(values[1:5])
            pose = np.eye(4)
            pose[:3, :3] = rotation.T
            pose[:3, 3] = -rotation.T @ np.array(values[5:8])
            images.append({'name': name_bytes.decode('utf-8'), 'id': values[0],
                           'camera_id': values[8], 'pose_cv': pose})
    if not images:
        raise ValueError('COLMAP model has no registered images')
    images.sort(key=lambda image: natural_key(image['name']))
    return cameras, images


def calibration(camera):
    model, p = camera['model'], camera['params']
    if model in {'SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL',
                 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE'}:
        fx, cx, cy = p[:3]
        fy, distortion = fx, p[3:]
    else:
        fx, fy, cx, cy = p[:4]
        distortion = p[4:]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    if min(fx, fy) <= 0 or not np.isfinite(p).all():
        raise ValueError(f'Invalid intrinsics: {camera}')
    if 'FISHEYE' in model:
        D = np.zeros(4)
    else:
        D = np.zeros(8 if model == 'FULL_OPENCV' else 4)
    D[:len(distortion)] = distortion
    return K, D, 'FISHEYE' in model


def make_alignment(images, center_name, origin, scale):
    centers = np.array([image['pose_cv'][:3, 3] for image in images])
    if center_name is None:
        center_index = int(np.argmin(np.linalg.norm(centers-centers.mean(0), axis=1)))
    else:
        matches = [i for i, image in enumerate(images) if image['name'] == center_name]
        if not matches:
            raise ValueError(f'Center image is not registered: {center_name}')
        center_index = matches[0]
    reference = images[center_index]['pose_cv']
    z = -reference[:3, 2]
    z /= np.linalg.norm(z)
    x = reference[:3, 0] - np.dot(reference[:3, 0], z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.stack([x, y, z])
    origin = reference[:3, 3].copy() if origin is None else np.array(origin, dtype=float)
    similarity = np.eye(4)
    similarity[:3, :3] = scale * rotation
    similarity[:3, 3] = -scale * rotation @ origin
    poses = []
    for image in images:
        original = image['pose_cv']
        result = np.eye(4)
        # Apply scale to translations/points only, never the pose rotation.
        result[:3, :3] = rotation @ original[:3, :3] @ np.diag([1., -1., -1.])
        result[:3, 3] = scale * rotation @ (original[:3, 3] - origin)
        if not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-8):
            raise ValueError('Non-orthonormal output rotation')
        if not np.isclose(np.linalg.det(result[:3, :3]), 1):
            raise ValueError('Output rotation is not right handed')
        poses.append(result)
    assert np.allclose(poses[center_index][:3, 2], [0, 0, 1], atol=1e-8)
    return poses, images[center_index]['name'], similarity, rotation, origin


def resolve_pairs(args, images):
    wet_root = args.input / 'images2'
    wet_names = sorted((p.relative_to(wet_root).as_posix() for p in wet_root.rglob('*')
                        if p.is_file() and p.suffix.lower() in EXTENSIONS), key=natural_key)
    if args.mapping:
        pairs = json.loads(args.mapping.read_text(encoding='utf-8'))
        if not isinstance(pairs, dict) or set(pairs) != {i['name'] for i in images}:
            raise ValueError('Mapping must be a JSON object with exactly all registered dry image names as keys')
        values = list(pairs.values())
        if any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
            raise ValueError('Mapping values must be unique image filenames')
        if not set(values).issubset(wet_names):
            raise ValueError('Mapping contains missing images2 files')
        return pairs
    # A partially registered model must never shift all subsequent pairings.
    dry_root = args.input / 'images'
    dry_names = sorted((p.relative_to(dry_root).as_posix() for p in dry_root.rglob('*')
                        if p.is_file() and p.suffix.lower() in EXTENSIONS), key=natural_key)
    if len(dry_names) != len(wet_names) or set(dry_names) != {i['name'] for i in images}:
        raise ValueError('Order pairing needs equally sized dry/wet sets and every dry image registered; use --mapping')
    if not args.pair_by_order and not args.inspect:
        raise ValueError('Capture correspondence is unknown: provide --mapping or confirm order with --pair-by-order; preview with --inspect')
    return dict(zip(dry_names, wet_names))


def write_point_cloud(source, output, similarity):
    points = []
    if not source.is_file():
        return 0
    with source.open('rb') as f:
        for _ in range(unpack(f, 'Q')[0]):
            row = unpack(f, 'QdddBBBd')
            f.seek(8 * unpack(f, 'Q')[0], 1)
            xyz = similarity[:3, :3] @ np.array(row[1:4]) + similarity[:3, 3]
            points.append((*xyz, *row[4:7]))
    with output.open('w', encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for x, y, z, r, g, b in points:
            f.write(f'{x:.10g} {y:.10g} {z:.10g} {r} {g} {b}\n')
    return len(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--input', type=Path, default=Path('data/MVviewer'))
    parser.add_argument('-o', '--output', type=Path, default=Path('data/MVviewer_blender'))
    parser.add_argument('--model', type=Path, help='Default: INPUT/sparse/0; binary COLMAP model')
    pair_group = parser.add_mutually_exclusive_group()
    pair_group.add_argument('--mapping', type=Path, help='JSON {dry_filename: wet_filename}')
    pair_group.add_argument('--pair-by-order', action='store_true', help='Confirm SAME physical camera capture order in both image sets')
    parser.add_argument('--center-image', help='Registered dry filename of vertical downward central camera; default nearest mean camera center')
    parser.add_argument('--origin', nargs=3, type=float, metavar=('X', 'Y', 'Z'), help='Origin in original COLMAP world coordinates; default central camera center')
    parser.add_argument('--scale', type=float, default=1., help='Positive world scale; default retains arbitrary COLMAP units')
    parser.add_argument('--focal', type=float, help='Shared focal length at ORIGINAL resolution; default largest calibrated fx/fy')
    parser.add_argument('--downsample', type=int, default=2, help='Output width/height divisor; default 2 (half resolution)')
    parser.add_argument('--test-image', help='Dry filename of held-out test/val view; default central reference camera (other views train)')
    parser.add_argument('--inspect', action='store_true', help='Print geometry and proposed pairs without writing output')
    args = parser.parse_args()
    if args.downsample < 1 or not np.isfinite(args.scale) or args.scale <= 0:
        parser.error('downsample >= 1 and finite scale > 0 required')
    if args.origin is not None and not np.isfinite(args.origin).all():
        parser.error('origin must be finite')
    model = args.model or args.input / 'sparse/0'
    cameras, images = read_model(model)
    pairs = resolve_pairs(args, images)
    poses, center_name, similarity, world_rotation, origin = make_alignment(images, args.center_image, args.origin, args.scale)
    # Keep the central view out of training by default.
    if args.test_image is None:
        args.test_image = center_name
    if args.test_image not in pairs or len(images) < 2:
        parser.error('test-image must be registered and leave at least one training view')
    print(f'Central camera: {center_name} (verify physical camera identity)')
    print('Origin (COLMAP):', origin.tolist(), '  scale:', args.scale)
    print('World +Z in COLMAP:', world_rotation[2].tolist())
    print('Dry calibration -> wet training image; output camera center:')
    for image, pose in zip(images, poses):
        print(f"  {image['name']} -> {pairs[image['name']]}  {pose[:3, 3].round(5).tolist()}")
    sizes = {(cameras[i['camera_id']]['width'], cameras[i['camera_id']]['height']) for i in images}
    if len(sizes) != 1:
        raise ValueError('Project NeRF loader requires common resolution; input cameras differ')
    source_w, source_h = next(iter(sizes))
    width, height = source_w // args.downsample, source_h // args.downsample
    if min(width, height) < 1:
        raise ValueError('Downsample produces an empty image')
    intrinsics = {i['camera_id']: calibration(cameras[i['camera_id']]) for i in images}
    focal = args.focal if args.focal is not None else max(max(K[0, 0], K[1, 1]) for K, _, _ in intrinsics.values())
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('Focal length must be finite and positive')
    # One scalar focal is mandatory: the project loader derives fy from fx.
    focal *= width / source_w
    K_out = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])
    print(f'Output {width}x{height}, shared focal={focal:.6f}; undistortion enabled')
    if args.inspect:
        print('Inspection only. Order pairing above is a proposal unless explicitly mapped.')
        return
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError(f'Refusing to overwrite nonempty output: {args.output}')
    # Validate every image before creating output; dry and wet sensor frames must match.
    for image in images:
        path = args.input / 'images2' / pairs[image['name']]
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape[:2] != (source_h, source_w):
            raise ValueError(f'Unreadable or wrong-size wet image: {path}')
    for split in ('train', 'test'):
        (args.output / split).mkdir(parents=True, exist_ok=True)
    train, test, records = [], [], []
    maps = {}
    for index, (image, pose) in enumerate(zip(images, poses)):
        cid = image['camera_id']
        if cid not in maps:
            K, D, fisheye = intrinsics[cid]
            mapper = cv2.fisheye.initUndistortRectifyMap if fisheye else cv2.initUndistortRectifyMap
            # Rectify at sensor resolution, then area-average to avoid aliasing.
            K_rect = np.diag([source_w/width, source_h/height, 1.]) @ K_out
            maps[cid] = mapper(K, D, np.eye(3), K_rect, (source_w, source_h), cv2.CV_32FC1)
        map_x, map_y = maps[cid]
        wet_name = pairs[image['name']]
        pixels = cv2.imread(str(args.input / 'images2' / wet_name), cv2.IMREAD_COLOR)
        remapped = cv2.remap(pixels, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = ((map_x >= 0) & (map_x <= source_w-1) & (map_y >= 0) & (map_y <= source_h-1))
        if (width, height) != (source_w, source_h):
            remapped = cv2.resize(remapped, (width, height), interpolation=cv2.INTER_AREA)
        is_test = image['name'] == args.test_image
        destinations = ['test'] if is_test else ['train']
        paths = {}
        for split in destinations:
            frames = train if split == 'train' else test
            name = f'{len(frames):05d}.png'
            target = args.output / split / name
            if not cv2.imwrite(str(target), remapped):
                raise OSError(f'Failed to save image: {target}')
            file_path = f'./{split}/{name}'
            frames.append({'file_path': file_path, 'transform_matrix': pose.tolist()})
            paths[split] = file_path
        records.append({'dry_image': image['name'], 'wet_image': wet_name, 'colmap_image_id': image['id'],
                        'colmap_camera_id': cid, 'file_path': paths.get('train', paths.get('test')),
                        'split_file_paths': paths, 'valid_fraction': float(valid.mean())})
    metadata = {'camera_angle_x': float(2*np.arctan(width/(2*focal)))}
    output_intrinsics = dict(metadata, w=width, h=height, fl_x=focal, fl_y=focal,
                             cx=width/2, cy=height/2, camera_model='PINHOLE')
    for split, frames in [('train', train), ('test', test), ('val', test)]:
        (args.output / f'transforms_{split}.json').write_text(json.dumps(dict(metadata, frames=frames), indent=2)+'\n', encoding='utf-8')
    count = write_point_cloud(model / 'points3D.bin', args.output / 'points3D.ply', similarity)
    report = {'center_image': center_name, 'origin_colmap': origin.tolist(), 'scale': args.scale,
              'world_rotation': world_rotation.tolist(),
              'colmap_world_to_output_world': similarity.tolist(),
              'output_world_to_colmap_world': np.linalg.inv(similarity).tolist(),
              'axis_convention': 'World +Z up; Blender camera +X right, +Y up, -Z forward',
              'ground_height': 'Unknown; default z=0 is the central camera center, not the ground',
              'pairing': 'explicit_mapping' if args.mapping else 'user_confirmed_capture_order',
              'held_out_dry_image': args.test_image,
              'evaluation_reuses_training': False,
              'output_intrinsics': output_intrinsics, 'source_cameras': cameras,
              'downsample': args.downsample, 'masks_generated': False,
              'source_model': str(model.resolve()), 'points3D_count': count, 'frames': records}
    (args.output / 'conversion.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Saved {len(train)} train / {len(test)} val-test views and {count} dry-scene points to {args.output}')
    print(f'Held-out test/val camera: {args.test_image}')


if __name__ == '__main__':
    main()
