
import shutil
import subprocess
from pathlib import Path

import cv2

from . import config as C


VIDEO_EXTS = [".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".MP4", ".MOV"]


def find_local_video(video_id, source=""):
    candidates = []
    if source and not source.lower().startswith("http") and source.lower() != "self":
        candidates.append(C.RAW_VIDEO_DIR / source)
    candidates += [C.RAW_VIDEO_DIR / f"{video_id}{ext}" for ext in VIDEO_EXTS]
    for p in candidates:
        if p.is_file():
            return p
    return None


def read_fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        return float(C.FPS)        
    return float(fps)


def frames_at_30fps(video_path, start_sec=0.0, end_sec=None):

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path} "
                           "(폴더 경로에 한글이 있으면 C:\\dance-shazam 같은 영문 경로로 옮겨 보세요)")
    src_fps = read_fps(cap)
    start_sec = start_sec or 0.0
    j = -1          # 원본 프레임 번호
    k = 0           # 30fps 프레임 번호
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            j += 1
            copies = 0
            while int((start_sec + (k + copies) / C.FPS) * src_fps + 0.5) == j:
                if end_sec is not None and start_sec + (k + copies) / C.FPS >= end_sec:
                    break
                copies += 1
            if end_sec is not None and start_sec + k / C.FPS >= end_sec:
                break
            if copies == 0:
                continue
            k += copies
            yield frame, copies, src_fps
    finally:
        cap.release()


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class Mp4Writer:

    def __init__(self, path, width, height, fps=C.FPS):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.stem + "_raw.mp4")
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"영상을 저장할 수 없습니다: {self.tmp}")
        self.frames = 0

    def write(self, frame, repeat=1):
        for _ in range(repeat):
            self.writer.write(frame)
            self.frames += 1

    def close(self):
        self.writer.release()
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(self.tmp), "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(self.path)]
            if subprocess.run(cmd).returncode == 0:
                self.tmp.unlink(missing_ok=True)
                return self.path
        if self.path.exists():
            self.path.unlink()
        self.tmp.rename(self.path)
        return self.path
