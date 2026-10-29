"""Interactive Viser inspection of converted Blender cameras and sparse points.

Run on the remote server in conda environment refracgs:
  python scripts/temp/visualize_mvviewer_blender.py -i data/MVviewer_blender
Then forward the viewer port from your local machine:
  ssh -i ~/.ssh/id_rsa -o IdentitiesOnly=yes -p 6000 \
      -N -L 8081:127.0.0.1:8081 yiming@47.104.26.211
Open http://127.0.0.1:8081. Use --check for geometry checks without a server.
The z=0 grid is the reference camera plane, NOT an estimated ground plane.
The Water surface estimate panel adds a movable horizontal plane; use --plane-z
to set its starting height and --plane-side-length to set its edge length.
The square center is always (0, 0, z). GUI changes do not edit data.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
import viser
from viser import transforms as tf


BLENDER_TO_CV = np.diag([1., -1., -1.])


def load_scene(root, max_points=100000):
    metadata = json.loads((root / 'transforms_train.json').read_text())
    report_path = root / 'conversion.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    records = {}
    for record in report.get('frames', []):
        records[record['file_path']] = record
        for path in record.get('split_file_paths', {}).values():
            records[path] = record
    frames = {}
    for split in ('train', 'val', 'test'):
        path = root / f'transforms_{split}.json'
        if not path.exists():
            continue
        for frame in json.loads(path.read_text())['frames']:
            key = frame['file_path']
            record = records.get(key, {})
            identity = record.get('dry_image', key)
            if identity in frames:
                frames[identity]['splits'].append(split)
                continue
            pose = np.array(frame['transform_matrix'], dtype=float)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError(f'Invalid pose: {key}')
            np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
            np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)
            record = records.get(key, {})
            frames[identity] = {'pose': pose, 'path': root / key, 'record': record,
                           'reference': record.get('dry_image') == report.get('center_image') and bool(record),
                           'splits': [split]}
    frames = list(frames.values())
    if not frames:
        raise ValueError('No cameras found')
    points_path = root / 'points3D.ply'
    if not points_path.exists():
        raise FileNotFoundError(f'Transformed point cloud missing: {points_path}')
    vertices = PlyData.read(str(points_path))['vertex']
    points = np.column_stack([vertices[k] for k in ('x', 'y', 'z')]).astype(np.float32)
    colors = np.column_stack([vertices[k] for k in ('red', 'green', 'blue')]).astype(np.uint8)
    finite = np.isfinite(points).all(axis=1)
    points, colors = points[finite], colors[finite]
    original_count = len(points)
    if not original_count:
        raise ValueError('Point cloud has no finite points')
    if original_count > max_points:
        choice = np.random.default_rng(0).choice(original_count, max_points, replace=False)
        points, colors = points[choice], colors[choice]
    centers = np.array([f['pose'][:3, 3] for f in frames])
    target = np.median(points, axis=0)
    bounds = np.concatenate([centers, np.quantile(points, [.02, .98], axis=0)])
    radius = max(float(np.linalg.norm(bounds-target, axis=1).max()), 1e-3)
    return {'root': root, 'metadata': metadata, 'report': report, 'frames': frames,
            'points': points, 'colors': colors, 'point_count': original_count,
            'target': target, 'radius': radius}


def check_scene(scene):
    report = scene['report']
    if report:
        similarity = np.array(report['colmap_world_to_output_world'])
        inverse = np.array(report['output_world_to_colmap_world'])
        np.testing.assert_allclose(similarity @ inverse, np.eye(4), atol=1e-8)
        origin = np.r_[report['origin_colmap'], 1.]
        np.testing.assert_allclose((similarity @ origin)[:3], [0, 0, 0], atol=1e-8)
    references = [frame for frame in scene['frames'] if frame['reference']]
    for frame in references:
        pose = frame['pose']
        # A Blender camera sees along -Z; Viser uses OpenCV +Z forward.
        np.testing.assert_allclose(-pose[:3, 2], [0, 0, -1], atol=1e-7)
        cv_rotation = pose[:3, :3] @ BLENDER_TO_CV
        np.testing.assert_allclose(cv_rotation[:, 2], -pose[:3, 2], atol=1e-8)
        if report.get('origin_colmap') is not None:
            print('Reference camera position:', pose[:3, 3].tolist())
    print(f"Loaded {len(scene['frames'])} unique cameras; {scene['point_count']} finite sparse points")
    print('Point cloud bounds:', scene['points'].min(0).tolist(), scene['points'].max(0).tolist())
    print('PASS: pose rotations, coordinate transforms, reference viewing direction')


def arrow_segments(start, direction, length):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    end = start + direction * length
    helper = np.eye(3)[int(np.argmin(np.abs(direction)))]
    side = np.cross(direction, helper)
    side /= np.linalg.norm(side)
    base = end - direction * length * .16
    return np.array([[start, end], [end, base+side*length*.06],
                     [end, base-side*length*.06]], dtype=np.float32)


def add_water_plane(server, scene, initial_z=0., initial_side_length=10.):
    """Square centered at (0, 0, z); side length uses converted world units."""
    if not np.isfinite(initial_side_length) or initial_side_length <= 0:
        raise ValueError('Water plane side length must be finite and positive')
    vertices = np.array([[-.5, -.5, 0], [.5, -.5, 0],
                         [.5, .5, 0], [-.5, .5, 0]], dtype=np.float32)
    plane = server.scene.add_mesh_simple('/water_estimate/plane', vertices=vertices,
                faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                color=(40, 140, 255), opacity=.25, side='double',
                position=(0., 0., initial_z), scale=(initial_side_length, initial_side_length, 1.),
                cast_shadow=False, receive_shadow=False)
    label = server.scene.add_label('/water_estimate/height_label',
                f'Water estimate: z = {initial_z:.4f}', position=(0., 0., initial_z))
    with server.gui.add_folder('Water surface estimate'):
        server.gui.add_markdown('Horizontal square centered at **(0, 0, z)**, normal **+Z**. '
            'Side length is the actual edge length in converted COLMAP units, not a multiplier. '
            'z=0 is the reference camera.')
        visible = server.gui.add_checkbox('Show water plane', initial_value=True)
        height = server.gui.add_number('Water plane Z', initial_value=float(initial_z), step=.01)
        opacity = server.gui.add_slider('Water opacity', min=0., max=1., step=.01, initial_value=.25)
        side_length = server.gui.add_number('Water plane side length',
                        initial_value=float(initial_side_length), min=1e-6, step=.01)
    @height.on_update
    def update_height(event):
        z = float(event.target.value)
        if not np.isfinite(z):
            height.value = float(plane.position[2])
            return
        with server.atomic():
            plane.position = (0., 0., z)
            label.position = (0., 0., z)
            label.text = f'Water estimate: z = {z:.4f}'
    @visible.on_update
    def update_visible(event):
        plane.visible = label.visible = event.target.value
    @opacity.on_update
    def update_opacity(event):
        plane.opacity = event.target.value
    @side_length.on_update
    def update_side_length(event):
        length = float(event.target.value)
        if not np.isfinite(length) or length <= 0:
            side_length.value = float(plane.scale[0])
            return
        plane.scale = (length, length, 1.)
    return {'plane': plane, 'label': label, 'height': height,
            'visible': visible, 'opacity': opacity, 'side_length': side_length}


def create_viewer(scene, host='127.0.0.1', port=8081, plane_z=0., plane_side_length=10.):
    server = viser.ViserServer(host=host, port=port, label='MVviewer coordinate inspection')
    server.scene.set_up_direction('+z')
    add_water_plane(server, scene, initial_z=plane_z, initial_side_length=plane_side_length)
    radius, target = scene['radius'], scene['target']
    axis_length = radius * .18
    server.scene.add_frame('/world', axes_length=axis_length, axes_radius=axis_length*.018)
    for axis, color, direction in [('X', (255, 65, 65), [1, 0, 0]),
                                    ('Y', (65, 230, 65), [0, 1, 0]),
                                    ('Z up', (70, 120, 255), [0, 0, 1])]:
        server.scene.add_label('/world_labels/'+axis, '+'+axis,
                               position=np.array(direction)*axis_length*1.1)
    grid = server.scene.add_grid('/reference_plane', width=radius*2, height=radius*2,
                                 plane='xy', cell_size=radius/10, section_size=radius/2)
    cloud = server.scene.add_point_cloud('/sparse_points', points=scene['points'],
                colors=scene['colors'], point_size=radius*.003, precision='float32', point_shape='circle')
    frustums, axes, arrows, labels, names = [], [], [], [], []
    info = server.gui.add_markdown('')
    frustum_size = radius * .11
    fov_x = scene['metadata']['camera_angle_x']
    w, h = scene['metadata'].get('w'), scene['metadata'].get('h')
    if w is None or h is None:
        pixels = cv2.imread(str(scene['frames'][0]['path']))
        if pixels is None:
            raise ValueError('Cannot determine image dimensions')
        h, w = pixels.shape[:2]
    aspect = w/h
    fov_y = 2*np.arctan(np.tan(fov_x/2)/aspect)
    for index, frame in enumerate(scene['frames']):
        pose = frame['pose']
        position, rotation = pose[:3, 3], pose[:3, :3]
        cv_rotation = rotation @ BLENDER_TO_CV
        quat = tf.SO3.from_matrix(cv_rotation).wxyz
        color = (255, 190, 30) if frame['reference'] else (40, 190, 235)
        name = frame['record'].get('dry_image', frame['path'].name)
        names.append(f"{index:02d} {'[reference] ' if frame['reference'] else ''}{name}")
        path = f'/cameras/camera_{index:03d}'
        image = cv2.imread(str(frame['path']))
        thumbnail = None
        if image is not None:
            thumbnail = cv2.cvtColor(cv2.resize(image, (320, max(1, round(320/aspect)))), cv2.COLOR_BGR2RGB)
        frustum = server.scene.add_camera_frustum(path+'/frustum', fov=float(fov_y),
                     aspect=aspect, scale=frustum_size, color=color, image=thumbnail,
                     position=position, wxyz=quat, thickness=1.5, thickness_units='screen')
        frustums.append(frustum)
        # Local axes intentionally show the stored Blender convention.
        axes.append(server.scene.add_frame(path+'/blender_axes', position=position,
                    wxyz=tf.SO3.from_matrix(rotation).wxyz, axes_length=axis_length*.35,
                    axes_radius=axis_length*.008, origin_color=color))
        arrows.append(server.scene.add_line_segments(path+'/view_direction',
                    points=arrow_segments(position, -rotation[:, 2], frustum_size*2),
                    colors=color, thickness=2.5, thickness_units='screen'))
        labels.append(server.scene.add_label(path+'/label', f"{index:02d} {'REF ' if frame['reference'] else ''}{name}",
                      position=position+np.array([0, 0, radius*.025])))
    server.gui.add_markdown(
        f"**{len(frustums)} cameras | {scene['point_count']:,} sparse points**\n\n"
        'World axes: red **+X**, green **+Y**, blue **+Z up**.\n\n'
        'Gold camera = central reference at origin. Cyan = other cameras. '
        'Arrows show viewing directions; local RGB axes use Blender conventions '
        '(camera looks along **-Z**).\n\n'
        '**z=0 grid passes through the reference camera; it is not the ground.** '
        'Sparse points come from dry calibration images.')
    toggles = [('Sparse points', [cloud]), ('Camera frustums', frustums),
               ('Camera local axes', axes), ('Viewing arrows', arrows),
               ('Camera names', labels), ('Reference z=0 grid', [grid])]
    for title, handles in toggles:
        checkbox = server.gui.add_checkbox(title, initial_value=True)
        @checkbox.on_update
        def _toggle(event, handles=handles):
            for handle in handles:
                handle.visible = event.target.value
    point_size = server.gui.add_slider('Point size', min=radius*.0005,
                    max=radius*.02, step=radius*.0005, initial_value=radius*.003)
    @point_size.on_update
    def _points(event):
        cloud.point_size = event.target.value
    camera_size = server.gui.add_slider('Frustum size', min=radius*.02,
                    max=radius*.4, step=radius*.01, initial_value=frustum_size)
    @camera_size.on_update
    def _cameras(event):
        for frame, frustum, arrow in zip(scene['frames'], frustums, arrows):
            frustum.scale = event.target.value
            pose = frame['pose']
            arrow.points = arrow_segments(pose[:3, 3], -pose[:3, 2], event.target.value*2)
    selection = server.gui.add_dropdown('Camera', options=names)
    def update_info():
        index = names.index(selection.value)
        frame = scene['frames'][index]
        pose = frame['pose']
        info.content = (f"**{names[index]}**\n\nPosition: `{pose[:3, 3].round(5).tolist()}`\n\n"
                        f"Viewing direction: `{(-pose[:3, 2]).round(5).tolist()}`\n\n"
                        f"Wet image: `{frame['record'].get('wet_image', frame['path'].name)}`\n\n"
                        f"Splits: {', '.join(frame['splits'])}")
    @selection.on_update
    def _selected(_):
        update_info()
    update_info()
    def overview(client):
        client.camera.up_direction = (0., 0., 1.)
        client.camera.position = target + radius*np.array([1., -1.3, .85])
        client.camera.look_at = target
    @server.on_client_connect
    def _connected(client):
        overview(client)
    reset = server.gui.add_button('Reset overview')
    @reset.on_click
    def _reset(event):
        overview(event.client)
    view = server.gui.add_button('Look through selected camera')
    @view.on_click
    def _view(event):
        pose = scene['frames'][names.index(selection.value)]['pose']
        with event.client.atomic():
            event.client.camera.position = pose[:3, 3]
            event.client.camera.look_at = pose[:3, 3] - pose[:3, 2]*radius
            event.client.camera.up_direction = pose[:3, 1]
            event.client.camera.fov = float(fov_y)
    # Clicking any frustum selects it and adopts its viewpoint.
    def register_click(frustum, index):
        @frustum.on_click
        def _click(event):
            selection.value = names[index]
            update_info()
            _view(event)
    for index, frustum in enumerate(frustums):
        register_click(frustum, index)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--input', type=Path, default=Path('data/MVviewer_blender'))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--max-points', type=int, default=100000, help='Deterministic display subsample; source is unchanged')
    parser.add_argument('--plane-z', type=float, default=0., help='Initial water estimate height in converted world coordinates; editable in GUI')
    parser.add_argument('--plane-side-length', type=float, default=10., help='Square edge length in converted world units; default 10, editable in GUI')
    parser.add_argument('--check', action='store_true', help='Validate scene without starting a server')
    args = parser.parse_args()
    if args.max_points < 1 or not 1 <= args.port <= 65535:
        parser.error('max-points must be positive; port must be in 1..65535')
    if not np.isfinite(args.plane_z):
        parser.error('plane-z must be finite')
    if not np.isfinite(args.plane_side_length) or args.plane_side_length <= 0:
        parser.error('plane-side-length must be finite and positive')
    scene = load_scene(args.input, args.max_points)
    check_scene(scene)
    if args.check:
        return
    server = create_viewer(scene, args.host, args.port, plane_z=args.plane_z,
                           plane_side_length=args.plane_side_length)
    print(f'Viewer ready: http://{args.host}:{args.port}', flush=True)
    try:
        while True:
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == '__main__':
    main()
