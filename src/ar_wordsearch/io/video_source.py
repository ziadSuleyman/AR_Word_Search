"""Unified video input interface for T1."""

from pathlib import Path
import cv2


class VideoSource:
    """Read frames from webcam, video file or image directory."""

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
    }

    def __init__(self, source=0, width=1280, height=720):
        self.source = source
        self.width = width
        self.height = height

        self.capture = None
        self.images = []
        self.image_index = 0
        self.mode = None

        self.open()

    def open(self):

        # Webcam
        if isinstance(self.source, int) or (
            isinstance(self.source, str)
            and self.source.strip().isdigit()
        ):

            camera_index = int(self.source)

            self.mode = "camera"
            self.capture = cv2.VideoCapture(camera_index)

            if not self.capture.isOpened():
                self.release()
                raise RuntimeError(
                    f"Could not open camera {camera_index}"
                )

            self.capture.set(
                cv2.CAP_PROP_FRAME_WIDTH, self.width
            )
            self.capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT, self.height
            )

            return

        path = Path(self.source).expanduser()

        if not path.exists():
            raise FileNotFoundError(
                f"Source not found: {path}"
            )

        # Image directory
        if path.is_dir():

            self.mode = "images"

            self.images = sorted(
                [
                    p for p in path.iterdir()
                    if p.suffix.lower() in self.IMAGE_EXTENSIONS
                ],
                key=lambda p: p.name.lower()
            )

            if not self.images:
                raise ValueError(
                    f"No supported images found in {path}"
                )

            return

        # Video file
        self.mode = "video"
        self.capture = cv2.VideoCapture(str(path))

        if not self.capture.isOpened():
            self.release()
            raise RuntimeError(
                f"Could not open video file: {path}"
            )

    def read(self):

        # Read next image from directory
        if self.mode == "images":

            while self.image_index < len(self.images):

                image_path = self.images[self.image_index]
                self.image_index += 1

                frame = cv2.imread(str(image_path))

                if frame is not None:
                    return True, frame

            return False, None

        # Read camera or video frame
        if self.capture is not None:
            return self.capture.read()

        return False, None

    def get_info(self):

        if self.mode == "images":
            return {
                "mode": self.mode,
                "total_images": len(self.images),
                "current_image": self.image_index
            }

        if self.capture is not None:
            return {
                "mode": self.mode,
                "width": int(
                    self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                ),
                "height": int(
                    self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                ),
                "fps": self.capture.get(cv2.CAP_PROP_FPS),
                "frame_count": int(
                    self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
                )
            }

        return {"mode": self.mode}

    def release(self):

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
