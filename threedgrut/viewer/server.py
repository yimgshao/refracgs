from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from typing import Callable, Iterator, Literal, Optional

import numpy as np
import viser

from threedgrut.utils.logger import logger


@dataclass(frozen=True, slots=True)
class CameraSnapshot:
    """ Viser camera snapshot """
    client_id: int
    received_at: float

    position: tuple[float, float, float]
    wxyz: tuple[float, float, float, float]
    look_at: tuple[float, float, float]
    up_direction: tuple[float, float, float]

    fov_y: float
    aspect: float
    near: float
    far: float

    image_width: Optional[int]
    image_height: Optional[int]


@dataclass(frozen=True, slots=True)
class RenderRequest:
    camera: CameraSnapshot
    width: int
    height: int
    jpeg_quality: int
    remove_surface: bool = False
    surface_visualization: Literal["mesh", "normals"] | None = None
    capture_time: float = 0.0


@dataclass(frozen=True, slots=True)
class WaterCommand:
    kind: Literal["download", "upload", "reset"]
    client_id: int | None = None
    filename: str = ""
    content: bytes = b""


@dataclass(frozen=True, slots=True)
class FramePacket:
    client_id: int
    image: np.ndarray
    jpeg_quality: int


class FrameSender:
    def __init__(self, server: viser.ViserServer) -> None:
        self._server = server
        self._condition = threading.Condition()
        self._pending: Optional[FramePacket] = None
        self._stopping = False

        self._thread = threading.Thread(
            target=self._worker,
            name="viser-frame-sender",
            daemon=True,
        )
        self._thread.start()

    def submit(self, packet: FramePacket) -> None:
        with self._condition:
            self._pending = packet
            self._condition.notify()

    def _worker(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()

                if self._stopping:
                    return

                packet = self._pending
                self._pending = None

            try:
                client = self._server.get_clients().get(packet.client_id)
                if client is None:
                    continue

                client.scene.set_background_image(
                    packet.image,
                    format="jpeg",
                    jpeg_quality=packet.jpeg_quality,
                )
            except Exception as error:
                logger.error(
                    f"Failed to encode/send Viser frame: {error}"
                )

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify_all()

        self._thread.join(timeout=2.0)


class ViserViewer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        default_fps: int = 2,
        default_height: int = 512,
        default_jpeg_quality: int = 70,
        max_width: int = 1920,
        dynamic_surface: bool = False,
    ) -> None:
        self._lock = threading.Lock()

        self._latest_camera: Optional[CameraSnapshot] = None

        self._next_render_at = 0.0

        self._dynamic_surface = dynamic_surface
        self._capture_time = 0.0
        self._last_playback_at: float | None = None

        self._max_width = max(1, int(max_width))
        self._water_commands: Queue[WaterCommand] = Queue(maxsize=2)
        self._trained_water_ply: bytes | None = None
        self._water_status: viser.GuiTextHandle | None = None

        self.server = viser.ViserServer(
            host=host,
            port=port,
            label="RefracGS Viewer",
            verbose=True,
        )

        self._init_gui(
            default_fps=default_fps,
            default_height=default_height,
            default_jpeg_quality=default_jpeg_quality,
        )
        self._install_callbacks()

        self._frame_sender = FrameSender(self.server)

        logger.info(
            f"Viser viewer started at http://{host}:{port}"
        )

    def _init_gui(
        self,
        default_fps: int,
        default_height: int,
        default_jpeg_quality: int,
    ) -> None:
        with self.server.gui.add_folder("Rendering"):
            self.live_render_checkbox = (
                self.server.gui.add_checkbox(
                    "Live rendering",
                    initial_value=True,
                )
            )
            self.view_mode_dropdown = self.server.gui.add_dropdown(
                "View mode",
                options=("With water", "Without water", "Water mesh", "Water normals"),
                initial_value="With water",
            )

            self.render_fps_slider = self.server.gui.add_slider(
                "FPS",
                min=1,
                max=60,
                step=1,
                initial_value=default_fps,
            )

            self.render_height_slider = self.server.gui.add_slider(
                "Height",
                min=128,
                max=1080,
                step=16,
                initial_value=default_height,
            )

            self.jpeg_quality_slider = self.server.gui.add_slider(
                "JPEG quality",
                min=30,
                max=95,
                step=5,
                initial_value=default_jpeg_quality,
            )

        if self._dynamic_surface:
            with self.server.gui.add_folder("Dynamic water"):
                self.playback_checkbox = self.server.gui.add_checkbox(
                    "Play", initial_value=False
                )
                self.capture_time_slider = self.server.gui.add_slider(
                    "Time", min=0.0, max=1.0, step=0.001, initial_value=0.0
                )
                self.loop_duration_slider = self.server.gui.add_slider(
                    "Seconds per loop", min=0.5, max=30.0, step=0.5, initial_value=5.0
                )

    def enable_water_editor(self, save_geometry: Callable[[str], None]) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "water_surface_trained.ply"
            save_geometry(str(path))
            self._trained_water_ply = path.read_bytes()

        with self.server.gui.add_folder("Water surface"):
            download = self.server.gui.add_button("Download trained water PLY")
            upload = self.server.gui.add_upload_button("Upload water PLY")
            reset = self.server.gui.add_button("Reset to trained surface")
            self._water_status = self.server.gui.add_text(
                "Status", initial_value="Using trained water surface", disabled=True
            )

        @download.on_click
        def on_download(event: viser.GuiEvent) -> None:
            self._enqueue_water_command(WaterCommand("download", client_id=event.client_id))

        @upload.on_upload
        async def on_upload(event: viser.GuiEvent) -> None:
            uploaded = event.target.value
            self._enqueue_water_command(
                WaterCommand("upload", filename=uploaded.name, content=uploaded.content)
            )

        @reset.on_click
        def on_reset(event: viser.GuiEvent) -> None:
            self._enqueue_water_command(WaterCommand("reset"))

    @contextmanager
    def uploaded_water_path(self, content: bytes) -> Iterator[str]:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "water_surface.ply"
            path.write_bytes(content)
            yield str(path)

    def _enqueue_water_command(self, command: WaterCommand) -> None:
        try:
            self._water_commands.put_nowait(command)
        except Full:
            self.set_water_status("Water editor is busy. Try again.")

    def pop_water_command(self) -> WaterCommand | None:
        try:
            return self._water_commands.get_nowait()
        except Empty:
            return None

    def send_trained_water_ply(self, client_id: int | None) -> None:
        if client_id is None or self._trained_water_ply is None:
            return
        client = self.server.get_clients().get(client_id)
        if client is not None:
            client.send_file_download("water_surface_trained.ply", self._trained_water_ply)

    def set_water_status(self, message: str, *, refresh: bool = False) -> None:
        if self._water_status is not None:
            self._water_status.value = message
        if refresh:
            with self._lock:
                self._next_render_at = 0.0

    def _install_callbacks(self) -> None:
        if self._dynamic_surface:
            @self.capture_time_slider.on_update
            def on_capture_time_update(event):
                if event.client is None:
                    return
                with self._lock:
                    self._capture_time = float(event.target.value)
                    self.playback_checkbox.value = False
                    self._last_playback_at = None
                    self._next_render_at = 0.0

            @self.playback_checkbox.on_update
            def on_playback_update(event):
                if event.client is None:
                    return
                with self._lock:
                    self._last_playback_at = None
                    self._next_render_at = 0.0

        @self.server.on_client_connect
        def on_client_connect(
            client: viser.ClientHandle,
        ) -> None:
            logger.info(
                "Viser client connected: "
                f"client_id={client.client_id}"
            )

            self._capture_camera(
                client_id=client.client_id,
                camera=client.camera,
            )

            @client.camera.on_update
            def on_camera_update(
                camera: viser.CameraHandle,
            ) -> None:
                self._capture_camera(
                    client_id=client.client_id,
                    camera=camera,
                )

        @self.server.on_client_disconnect
        def on_client_disconnect(
            client: viser.ClientHandle,
        ) -> None:
            with self._lock:
                if (
                    self._latest_camera is not None
                    and self._latest_camera.client_id == client.client_id
                ):
                    self._latest_camera = None
                    self._last_playback_at = None

            logger.info(
                "Viser client disconnected: "
                f"client_id={client.client_id}"
            )

    def _capture_camera(
        self,
        client_id: int,
        camera: viser.CameraHandle,
    ) -> None:
        now = time.monotonic()

        with self._lock:
            snapshot = CameraSnapshot(
                client_id=client_id,
                received_at=now,
                position=tuple(
                    float(value)
                    for value in camera.position
                ),
                wxyz=tuple(
                    float(value)
                    for value in camera.wxyz
                ),
                look_at=tuple(
                    float(value)
                    for value in camera.look_at
                ),
                up_direction=tuple(
                    float(value)
                    for value in camera.up_direction
                ),
                fov_y=float(camera.fov),
                aspect=float(camera.aspect),
                near=float(camera.near),
                far=float(camera.far),
                image_width=self._optional_int(
                    camera.image_width
                ),
                image_height=self._optional_int(
                    camera.image_height
                ),
            )

            self._latest_camera = snapshot

    def try_make_render_request(
        self,
    ) -> Optional[RenderRequest]:
        if not self.live_render_checkbox.value:
            with self._lock:
                self._last_playback_at = None
            return None

        now = time.monotonic()
        fps = max(1, int(self.render_fps_slider.value))

        with self._lock:
            if now < self._next_render_at:
                return None

            camera = self._latest_camera
            if camera is None:
                return None

            self._next_render_at = now + 1.0 / fps

        if (
            not math.isfinite(camera.aspect)
            or camera.aspect <= 0.0
        ):
            return None

        if (
            not math.isfinite(camera.fov_y)
            or camera.fov_y <= 0.0
            or camera.fov_y >= math.pi
        ):
            return None

        height = int(self.render_height_slider.value)
        width = max(
            1,
            int(round(height * camera.aspect)),
        )

        if width > self._max_width:
            scale = self._max_width / width
            width = self._max_width
            height = max(1, int(round(height * scale)))

        with self._lock:
            if self._dynamic_surface and self.playback_checkbox.value:
                if self._last_playback_at is not None:
                    elapsed = now - self._last_playback_at
                    duration = float(self.loop_duration_slider.value)
                    self._capture_time = (self._capture_time + elapsed / duration) % 1.0
                self._last_playback_at = now
                self.capture_time_slider.value = self._capture_time
            capture_time = self._capture_time

        mode = self.view_mode_dropdown.value
        surface_visualization = {
            "Water mesh": "mesh",
            "Water normals": "normals",
        }.get(mode)

        return RenderRequest(
            camera=camera,
            width=width,
            height=height,
            jpeg_quality=int(self.jpeg_quality_slider.value),
            remove_surface=mode == "Without water",
            surface_visualization=surface_visualization,
            capture_time=capture_time,
        )

    def publish_frame(
        self,
        request: RenderRequest,
        image: np.ndarray,
    ) -> None:
        expected_shape = (
            request.height,
            request.width,
            3,
        )

        if image.dtype != np.uint8:
            raise ValueError(
                "Viewer image must be uint8, "
                f"got {image.dtype}"
            )

        if image.shape != expected_shape:
            raise ValueError(
                "Unexpected Viewer image shape: "
                f"expected={expected_shape}, "
                f"actual={image.shape}"
            )

        self._frame_sender.submit(
            FramePacket(
                client_id=request.camera.client_id,
                image=image,
                jpeg_quality=request.jpeg_quality,
            )
        )

    def get_latest_camera(
        self,
    ) -> Optional[CameraSnapshot]:
        with self._lock:
            return self._latest_camera

    @staticmethod
    def _optional_int(
        value: object,
    ) -> Optional[int]:
        return None if value is None else int(value)

    def stop(self) -> None:
        self._frame_sender.stop()
        self.server.stop()
