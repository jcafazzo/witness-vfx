"""Subprocess and file helpers."""
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
FFMPEG = os.environ.get("FFMPEG", "/opt/homebrew/bin/ffmpeg")


def blender_jobs(wanted=3):
    """How many Blenders to run at once: overlap them only when the machine has room."""
    return 1 if os.getloadavg()[0] > 1.5 * os.cpu_count() else wanted


@contextmanager
def scratch_dir():
    with tempfile.TemporaryDirectory(prefix="witness-") as folder:
        yield Path(folder)


def blender(script, *arguments):
    command = [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(HERE / script), "--", *map(str, arguments)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in process.stdout:
        tail = (tail + [line])[-60:]
        if line.startswith(("sample ", "lidar ", "cycles ", "scene ", "Error", "Traceback")):
            print("  blender:", line.rstrip(), flush=True)
    if process.wait():
        raise RuntimeError(f"Blender failed in {script}:\n" + "".join(tail))


def encode(pattern, target, fps, count):
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(pattern), "-frames:v", str(count),
                    "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709", "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(target)], check=True)


def write_json(path, data, compact=False):
    """Write through a temporary file so an interrupted run never leaves half a manifest."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) if compact else json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
