# =============================================================
# backend/core/video_loader.py
# =============================================================
# Responsible for:
#   - Loading video/image files via FFmpeg (PyAV)
#   - Extracting + sampling frames as NumPy arrays
#   - Preserving continuous target-FPS frames for temporal/sync agents
#   - Preserving native-resolution sampled frames for frequency/DCT agent
#   - Extracting + anti-aliased resampling audio via AudioResampler
#   - Aspect-ratio safe resolution normalization
#   - Returning clean VideoData object to pipeline
# =============================================================

import time
import pathlib
from dataclasses import dataclass, field
from typing import Optional

import av
import cv2
import numpy as np
import yaml
from loguru import logger

def _load_config() -> dict:
    """Load master config.yaml from configs directory."""
    config_path = pathlib.Path(__file__).parent.parent / "configs" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = _load_config()
VIDEO_CFG = CFG["video"]
IMAGE_CFG = CFG["image"]
SYS_CFG   = CFG["system"]

class VideoLoadError(Exception):
    """Raised when video file cannot be opened or decoded."""
    pass


class UnsupportedFormatError(Exception):
    """Raised when file format is not in supported list."""
    pass


class FileTooLargeError(Exception):
    """Raised when file exceeds max_file_size_mb."""
    pass


class InsufficientFramesError(Exception):
    """Raised when video has fewer frames than min_frames."""
    pass

@dataclass
class VideoData:
    """
    Clean container returned to the pipeline.
    Every agent reads from this object — never from raw files.
    """

    # --- Core content (Sampled for Agents 1, 3, 5) ---
    frames: list = field(default_factory=list)
    # List of np.ndarray — shape (H, W, 3), BGR, uint8 (aspect-ratio preserved)

    raw_frames: list = field(default_factory=list)
    # List of np.ndarray — native resolution BGR uint8 for Agent 3 (FFT/DCT 8x8 grid)

    timestamps: list = field(default_factory=list)
    # Timestamp in seconds for each frame in frames[]

    # --- Continuous temporal content (Normalized to target_fps for Agents 2, 4) ---
    temporal_frames: list = field(default_factory=list)
    # Continuous sequence at target_fps for blink, optical flow, and lip-sync

    temporal_timestamps: list = field(default_factory=list)
    # Timestamp in seconds for each frame in temporal_frames[]

    # --- Video metadata ---
    file_path:         str   = ""
    file_name:         str   = ""
    file_format:       str   = ""
    is_video:          bool  = True    # False = static image
    fps:               float = 0.0     # Original FPS
    effective_fps:     float = 0.0     # Normalized FPS for temporal_frames
    total_frames:      int   = 0       # Total frames in original
    sampled_frames:    int   = 0       # How many sampled frames we kept
    duration_seconds:  float = 0.0     # Total container duration
    analyzed_duration: float = 0.0     # Duration covered by extracted frames
    width:             int   = 0       # Original width
    height:            int   = 0       # Original height
    resized_width:     int   = 0       # Aspect-safe normalized width
    resized_height:    int   = 0       # Aspect-safe normalized height
    codec:             str   = ""      # e.g. "h264", "vp9"

    # --- Audio ---
    audio_array:      Optional[np.ndarray] = None
    # Raw waveform — shape (num_samples,), float32, mono, [-1.0, 1.0]
    audio_sr:         int   = 16000   # Sample rate (Hz)
    has_audio:        bool  = False
    audio_duration_s: float = 0.0

    # --- Quick pre-checks ---
    has_face:         bool  = False   # Set by content_router later
    face_confidence:  float = 0.0

    # --- Processing info ---
    load_time_seconds: float = 0.0
    sample_rate_used:  int   = 8      # Which Nth target-FPS frame was taken
    error:             Optional[str] = None   # None = success


class VideoLoader:
    """
    Loads video or image files and returns a clean VideoData object.

    Usage:
        loader = VideoLoader()
        data   = loader.load("path/to/video.mp4")

        # Access sampled frames (Agents 1, 5)
        for frame in data.frames:
            pass

        # Access unresized sampled frames (Agent 3 FFT/DCT)
        for raw_frame in data.raw_frames:
            pass

        # Access continuous frames (Agents 2, 4)
        for t_frame in data.temporal_frames:
            pass

        # Access audio (Agent 4)
        if data.has_audio:
            waveform = data.audio_array   # shape (N,) float32
    """

    def __init__(self):
        self.sample_rate        = VIDEO_CFG.get("frame_sample_rate", 8)
        self.max_frames         = VIDEO_CFG.get("max_frames", 500)
        self.min_frames         = VIDEO_CFG.get("min_frames", 10)
        self.target_fps         = float(VIDEO_CFG.get("target_fps", 30))
        self.target_width       = VIDEO_CFG.get("resize_width", 640)
        self.target_height      = VIDEO_CFG.get("resize_height", 480)
        self.max_size_mb        = VIDEO_CFG.get("max_file_size_mb", 500)

        self.image_target_width  = IMAGE_CFG.get("resize_width", 1024)
        self.image_target_height = IMAGE_CFG.get("resize_height", 1024)
        self.image_max_size_mb   = IMAGE_CFG.get("max_file_size_mb", 50)

        self.audio_sr           = CFG["agents"]["audio"].get("sample_rate", 16000)

        self.supported_video = set(VIDEO_CFG.get("supported_formats", [
            ".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"
        ]))
        self.supported_image = set(IMAGE_CFG.get("supported_formats", [
            ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"
        ]))

        logger.info("VideoLoader initialized")
        logger.debug(
            f"  sample_rate={self.sample_rate}, "
            f"max_frames={self.max_frames}, "
            f"target_fps={self.target_fps}, "
            f"video_bound={self.target_width}x{self.target_height}, "
            f"image_bound={self.image_target_width}x{self.image_target_height}"
        )
    def load(self, file_path: str) -> VideoData:
        """
        Load a video or image file.

        Args:
            file_path: Absolute or relative path to file.

        Returns:
            VideoData object with frames, audio, and metadata.
            On failure, VideoData.error is set (not an exception).
        """
        start_time = time.time()
        path       = pathlib.Path(file_path).resolve()

        logger.info(f"Loading file: {path.name}")

        # --- Step 1: Validate file ---
        try:
            self._validate_file(path)
        except (FileNotFoundError,
                UnsupportedFormatError,
                FileTooLargeError) as e:
            logger.error(f"Validation failed: {e}")
            return VideoData(
                file_path=str(path),
                file_name=path.name,
                error=str(e)
            )

        ext = path.suffix.lower()

        # --- Step 2: Route to correct loader ---
        try:
            if ext in self.supported_image:
                data = self._load_image(path)
            else:
                data = self._load_video(path)
        except Exception as e:
            logger.error(f"Failed to load {path.name}: {e}")
            return VideoData(
                file_path=str(path),
                file_name=path.name,
                file_format=ext,
                error=f"Load failed: {str(e)}"
            )

        data.load_time_seconds = round(time.time() - start_time, 3)
        logger.info(
            f"Loaded {path.name} -> "
            f"sampled={data.sampled_frames}, "
            f"temporal={len(data.temporal_frames)}, "
            f"audio={data.has_audio}, "
            f"time={data.load_time_seconds}s"
        )
        return data
    def _load_video(self, path: pathlib.Path) -> VideoData:
        """Extract frames + audio from video file using PyAV with safe context management."""

        data             = VideoData()
        data.file_path   = str(path)
        data.file_name   = path.name
        data.file_format = path.suffix.lower()
        data.is_video    = True

        try:
            container = av.open(str(path))
        except av.AVError as e:
            raise VideoLoadError(f"PyAV cannot open file: {e}")

        with container:
            # --- Video stream metadata ---
            video_stream = self._get_video_stream(container)
            if video_stream is None:
                raise VideoLoadError("No video stream found in file")

            raw_rate = video_stream.average_rate or video_stream.guessed_rate
            data.fps = float(raw_rate) if raw_rate is not None else self.target_fps
            if data.fps <= 0:
                data.fps = self.target_fps

            data.codec  = video_stream.codec_context.name
            data.width  = video_stream.codec_context.width
            data.height = video_stream.codec_context.height

            # Duration — try stream first, then container
            if video_stream.duration and video_stream.time_base:
                data.duration_seconds = float(
                    video_stream.duration * video_stream.time_base
                )
            elif container.duration:
                data.duration_seconds = float(container.duration) / 1_000_000

            data.total_frames = (
                int(video_stream.frames)
                if video_stream.frames and video_stream.frames > 0
                else int(data.fps * data.duration_seconds)
            )

            logger.debug(
                f"Video stream: {data.width}x{data.height} "
                f"@ {data.fps:.2f}fps, "
                f"duration={data.duration_seconds:.1f}s, "
                f"codec={data.codec}"
            )

            # --- Extract frames (both sampled and target-FPS temporal) ---
            (
                frames,
                raw_frames,
                timestamps,
                temporal_frames,
                temporal_timestamps,
                effective_fps,
            ) = self._extract_frames(container, video_stream, data.fps)

            if len(frames) < self.min_frames:
                raise InsufficientFramesError(
                    f"Only {len(frames)} sampled frames extracted "
                    f"({len(temporal_frames)} temporal frames), "
                    f"minimum required: {self.min_frames}"
                )

            data.frames              = frames
            data.raw_frames          = raw_frames
            data.timestamps          = timestamps
            data.temporal_frames     = temporal_frames
            data.temporal_timestamps = temporal_timestamps
            data.effective_fps       = effective_fps
            data.sampled_frames      = len(frames)
            data.sample_rate_used    = self.sample_rate
            data.resized_height, data.resized_width = frames[0].shape[:2]

            # Update duration if container metadata was missing (e.g. MKV/WebM)
            max_ts = max(
                timestamps[-1] if timestamps else 0.0,
                temporal_timestamps[-1] if temporal_timestamps else 0.0
            )
            data.analyzed_duration = round(max_ts, 3)
            if data.duration_seconds <= 0:
                data.duration_seconds = data.analyzed_duration

            # --- Extract audio bounded to analyzed video window ---
            container.seek(0)
            audio_array, audio_sr = self._extract_audio(
                container,
                max_duration_s=data.analyzed_duration + 0.5 if data.analyzed_duration > 0 else None
            )
            data.audio_array = audio_array
            data.audio_sr    = audio_sr
            data.has_audio   = audio_array is not None

            if data.has_audio:
                data.audio_duration_s = round(len(audio_array) / audio_sr, 3)
                logger.debug(
                    f"Audio: {audio_sr}Hz, "
                    f"duration={data.audio_duration_s:.1f}s"
                )
            else:
                logger.warning(f"No audio track in {path.name}")

        return data


    def _extract_frames(
        self,
        container: av.container.InputContainer,
        video_stream,
        source_fps: float
    ) -> tuple[list, list, list, list, list, float]:
        """
        Decode video frames, normalize timeline to target_fps for temporal/sync
        agents, and sample every Nth normalized frame for visual/frequency agents.

        Returns:
            (frames, raw_frames, timestamps, temporal_frames, temporal_timestamps, effective_fps)
        """
        frames              = []
        raw_frames          = []
        timestamps          = []
        temporal_frames     = []
        temporal_timestamps = []

        # Enable multi-threaded decoding in FFmpeg
        video_stream.thread_type = "AUTO"

        # FPS normalization step: if source_fps > target_fps (e.g. 60fps -> 30fps),
        # sub-sample onto target_fps grid; otherwise keep native frame cadence.
        fps_step = max(1.0, source_fps / self.target_fps) if self.target_fps > 0 else 1.0
        effective_fps = round(source_fps / fps_step, 3)

        raw_idx          = 0
        next_target_idx  = 0.0
        norm_idx         = 0

        for packet in container.demux(video_stream):
            if len(frames) >= self.max_frames:
                logger.debug(f"Reached max_frames cap: {self.max_frames}")
                break

            try:
                for av_frame in packet.decode():
                    if len(frames) >= self.max_frames:
                        break

                    # Check if current raw frame falls on the normalized target_fps timeline
                    if raw_idx >= int(round(next_target_idx)):
                        bgr = self._av_frame_to_bgr(av_frame)

                        if bgr is not None:
                            # Calculate accurate timestamp in seconds
                            if av_frame.pts is not None and video_stream.time_base:
                                ts = float(av_frame.pts * video_stream.time_base)
                            else:
                                ts = raw_idx / source_fps
                            ts = round(ts, 3)

                            # Aspect-ratio preserving resize for general processing
                            bgr_resized = self._resize_keep_aspect(
                                bgr,
                                self.target_width,
                                self.target_height
                            )

                            # Store in continuous temporal stream (for Agents 2 & 4)
                            temporal_frames.append(bgr_resized)
                            temporal_timestamps.append(ts)

                            # Sample every Nth normalized frame (for Agents 1, 3 & 5)
                            if norm_idx % self.sample_rate == 0:
                                frames.append(bgr_resized)
                                raw_frames.append(bgr)  # Unresized for Agent 3 DCT/FFT
                                timestamps.append(ts)

                            norm_idx += 1

                        next_target_idx += fps_step

                    raw_idx += 1

            except av.AVError as e:
                # Skip corrupt packets — don't crash
                logger.warning(f"Skipping corrupt packet at frame {raw_idx}: {e}")
                continue

        logger.debug(
            f"Extracted {len(frames)} sampled frames and "
            f"{len(temporal_frames)} temporal frames from {raw_idx} raw frames"
        )
        return (
            frames,
            raw_frames,
            timestamps,
            temporal_frames,
            temporal_timestamps,
            effective_fps,
        )


    def _extract_audio(
        self,
        container: av.container.InputContainer,
        max_duration_s: Optional[float] = None
    ) -> tuple[Optional[np.ndarray], int]:
        """
        Extract audio track as mono float32 waveform using FFmpeg's native
        AudioResampler (proper anti-aliasing + layout downmixing).

        Returns:
            (audio_array, sample_rate)
            audio_array: np.ndarray shape (N,) float32 in [-1.0, 1.0], or None
            sample_rate: int (resampled to self.audio_sr)
        """
        audio_streams = container.streams.audio

        if not audio_streams:
            return None, self.audio_sr

        audio_stream = audio_streams[0]
        resampler = av.AudioResampler(
            format="fltp",       # 32-bit float planar
            layout="mono",       # FFmpeg native stereo/surround -> mono downmix
            rate=self.audio_sr   # Anti-aliased resampling to target Hz
        )

        raw_chunks   = []
        total_samples = 0
        max_samples  = (
            int(max_duration_s * self.audio_sr)
            if max_duration_s is not None and max_duration_s > 0
            else None
        )

        try:
            for packet in container.demux(audio_stream):
                for frame in packet.decode():
                    resampled_frames = resampler.resample(frame)
                    for r_frame in resampled_frames:
                        # Shape for "fltp" + "mono" is (1, samples)
                        chunk = r_frame.to_ndarray()[0]
                        raw_chunks.append(chunk)
                        total_samples += len(chunk)

                if max_samples is not None and total_samples >= max_samples:
                    break

            # Flush buffered samples from resampler
            if max_samples is None or total_samples < max_samples:
                for r_frame in resampler.resample(None):
                    chunk = r_frame.to_ndarray()[0]
                    raw_chunks.append(chunk)
                    total_samples += len(chunk)

        except av.AVError as e:
            logger.warning(f"Audio extraction partial failure: {e}")

        if not raw_chunks:
            return None, self.audio_sr

        # Concatenate all chunks into 1D float32 array
        audio = np.concatenate(raw_chunks, axis=0).astype(np.float32)

        if max_samples is not None and len(audio) > max_samples:
            audio = audio[:max_samples]

        # Clamp/normalize only if peaks exceed [-1.0, 1.0]
        max_val = np.abs(audio).max() if len(audio) > 0 else 0.0
        if max_val > 1.0:
            audio = audio / max_val

        logger.debug(f"Audio extracted: {len(audio)} samples @ {self.audio_sr}Hz")
        return audio, self.audio_sr


    def _load_image(self, path: pathlib.Path) -> VideoData:
        """
        Load a static image as a single-frame VideoData using IMAGE_CFG bounds.
        Agents handle images as 1-frame videos.
        """
        data             = VideoData()
        data.file_path   = str(path)
        data.file_name   = path.name
        data.file_format = path.suffix.lower()
        data.is_video    = False
        data.fps         = 1.0
        data.effective_fps = 1.0
        data.has_audio   = False

        img = cv2.imread(str(path))
        if img is None:
            raise VideoLoadError(f"OpenCV cannot read image: {path.name}")

        data.height, data.width = img.shape[:2]
        data.total_frames       = 1

        # Resize using IMAGE_CFG limits while preserving aspect ratio
        img_resized = self._resize_keep_aspect(
            img,
            self.image_target_width,
            self.image_target_height
        )

        data.resized_height, data.resized_width = img_resized.shape[:2]
        data.frames              = [img_resized]
        data.raw_frames          = [img]
        data.timestamps          = [0.0]
        data.temporal_frames     = [img_resized]
        data.temporal_timestamps = [0.0]
        data.sampled_frames      = 1
        data.duration_seconds    = 0.0
        data.analyzed_duration   = 0.0

        logger.debug(
            f"Image loaded: {data.width}x{data.height} -> "
            f"{data.resized_width}x{data.resized_height}"
        )
        return data

    def _validate_file(self, path: pathlib.Path) -> None:
        """Check file exists, format supported, size within limit."""

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        all_supported = self.supported_video | self.supported_image

        if ext not in all_supported:
            raise UnsupportedFormatError(
                f"Format '{ext}' not supported. "
                f"Supported: {sorted(all_supported)}"
            )

        size_mb = path.stat().st_size / (1024 * 1024)
        limit   = (
            self.max_size_mb
            if ext in self.supported_video
            else self.image_max_size_mb
        )

        if size_mb > limit:
            raise FileTooLargeError(
                f"File size {size_mb:.1f}MB exceeds limit {limit}MB"
            )

        logger.debug(f"Validation passed: {path.name} ({size_mb:.1f}MB)")


    def _get_video_stream(self, container: av.container.InputContainer):
        """Return first valid video stream, or None."""
        streams = container.streams.video
        if not streams:
            return None
        return streams[0]


    def _av_frame_to_bgr(self, frame: av.VideoFrame) -> Optional[np.ndarray]:
        """Convert AV VideoFrame directly to NumPy BGR array (single-step)."""
        try:
            return frame.to_ndarray(format="bgr24")
        except Exception as e:
            logger.warning(f"Frame conversion failed: {e}")
            return None


    def _resize_keep_aspect(
        self,
        img: np.ndarray,
        max_width: int,
        max_height: int
    ) -> np.ndarray:
        """
        Resize image to fit within (max_width, max_height) while preserving
        aspect ratio (prevents facial landmark distortion) and keeping even dimensions.
        """
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return img

        scale = min(max_width / w, max_height / h)

        # Do not upscale smaller frames unnecessarily; only downscale if exceeding bounds
        if scale >= 1.0:
            return img.copy()

        new_w = max(2, int(round(w * scale)))
        new_h = max(2, int(round(h * scale)))

        # Ensure even dimensions for video codec/pipeline compatibility
        new_w -= new_w % 2
        new_h -= new_h % 2

        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


    def get_metadata_only(self, file_path: str) -> dict:
        """
        Fast metadata extraction without loading frames.
        Used by content_router for quick pre-checks.
        """
        path = pathlib.Path(file_path).resolve()

        try:
            with av.open(str(path)) as container:
                vs = self._get_video_stream(container)
                raw_rate = (vs.average_rate or vs.guessed_rate) if vs else None
                fps = float(raw_rate) if raw_rate is not None else 0.0

                duration_s = 0.0
                if vs and vs.duration and vs.time_base:
                    duration_s = float(vs.duration * vs.time_base)
                elif container.duration:
                    duration_s = float(container.duration) / 1_000_000

                meta = {
                    "file_name":   path.name,
                    "file_format": path.suffix.lower(),
                    "size_mb":     round(path.stat().st_size / (1024 * 1024), 2),
                    "has_video":   vs is not None,
                    "has_audio":   len(container.streams.audio) > 0,
                    "fps":         round(fps, 2),
                    "width":       vs.codec_context.width if vs else 0,
                    "height":      vs.codec_context.height if vs else 0,
                    "codec":       vs.codec_context.name if vs else "",
                    "duration_s":  round(duration_s, 3),
                }
                return meta

        except Exception as e:
            return {"error": str(e), "file_name": path.name}

if __name__ == "__main__":
    import sys

    # Setup basic console logging for test
    logger.remove()
    logger.add(sys.stdout, level="DEBUG")

    if len(sys.argv) < 2:
        print("Usage: python video_loader.py <path_to_video>")
        print("Example: python video_loader.py test.mp4")
        sys.exit(1)

    test_path = sys.argv[1]
    print(f"\n{'='*50}")
    print(f"Testing VideoLoader with: {test_path}")
    print(f"{'='*50}\n")

    loader = VideoLoader()
    result = loader.load(test_path)

    if result.error:
        print(f"\n❌ ERROR: {result.error}")
        sys.exit(1)

    print(f"\n✅ SUCCESS")
    print(f"   Sampled frames   : {result.sampled_frames}")
    print(f"   Temporal frames  : {len(result.temporal_frames)}")
    print(f"   Video duration   : {result.duration_seconds:.1f}s (analyzed: {result.analyzed_duration:.1f}s)")
    print(f"   Original FPS     : {result.fps:.2f} (effective: {result.effective_fps:.2f})")
    print(f"   Original Res     : {result.width}x{result.height}")
    print(f"   Normalized Res   : {result.resized_width}x{result.resized_height}")
    print(f"   Has audio        : {result.has_audio}")
    print(f"   Load time        : {result.load_time_seconds}s")

    if result.sampled_frames > 0:
        f = result.frames[0]
        rf = result.raw_frames[0]
        print(f"   Frame shape      : {f.shape} (raw: {rf.shape})")
        print(f"   Frame dtype      : {f.dtype}")

    if result.has_audio:
        print(f"   Audio samples    : {len(audio_array)}")
        print(f"   Audio SR         : {result.audio_sr}Hz")

