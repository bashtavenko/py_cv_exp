"""Step 1: MediaPipe turns each video into a (frames, 49, 2) array.

wget -P models https://storage.googleapis.com/mediapipe-models
/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from absl import app, flags, logging

FLAGS = flags.FLAGS
flags.DEFINE_string("data_dir", "datasets/ASL_Citizen",
                    "Has splits/ and videos/.")
flags.DEFINE_string("landmarks_dir", "output/landmarks", "One .npy per video.")
flags.DEFINE_string("task_model", "models/holistic_landmarker.task",
                    "MediaPipe model file.")
flags.DEFINE_integer("num_glosses", 100, "Signs to use; 0 means all.")
flags.DEFINE_integer("workers", 6, "Videos processed in parallel.")

# Nose, shoulders, elbows, wrists. Then 21 points per hand.
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]
NUM_POINTS = len(POSE_IDS) + 21 + 21


def read_split(data_dir, name):
    """Returns (video file, gloss) pairs."""
    with open(Path(data_dir) / "splits" / f"{name}.csv") as f:
        rows = list(csv.reader(f))[1:]  # Skip header.
    return [(r[1], r[2].strip()) for r in rows]


def select_glosses(data_dir, num_glosses):
    """Same choice as the Swin script, so the results are comparable."""
    glosses = sorted({g for _, g in read_split(data_dir, "train")})
    return glosses[:num_glosses] if num_glosses else glosses


def extract(video_path, task_model):
    """Pixel coordinates per frame; NaN where nothing was detected."""
    vision = mp.tasks.vision
    options = vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=task_model),
        running_mode=vision.RunningMode.VIDEO)
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0

    frames = []
    # A new landmarker per video, so tracking never carries over.
    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(
                image, int(len(frames) * 1000 / fps))
            h, w = bgr.shape[:2]
            # MP gives z axis which is relative to face. Throw z away.
            points = np.full((NUM_POINTS, 2), np.nan, dtype=np.float32)
            for start, found, ids in (
                    (0, result.pose_landmarks, POSE_IDS),
                    (7, result.left_hand_landmarks, range(21)),
                    (28, result.right_hand_landmarks, range(21))):
                if found:
                    points[start:start + len(ids)] = [
                        (found[i].x * w, found[i].y * h) for i in ids]
            frames.append(points)
    capture.release()
    if not frames:
        raise ValueError(f"No frames read from {video_path}")
    return np.stack(frames)


def process(name, data_dir, out_dir, task_model):
    out = Path(out_dir) / f"{Path(name).stem}.npy"
    if out.exists():  # Lets an interrupted run continue.
        return
    points = extract(Path(data_dir) / "videos" / name, task_model)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, points)
    tmp.rename(out)


def main(argv):
    del argv
    if not Path(FLAGS.task_model).is_file():
        raise app.UsageError(f"Missing {FLAGS.task_model}")
    Path(FLAGS.landmarks_dir).mkdir(parents=True, exist_ok=True)
    glosses = set(select_glosses(FLAGS.data_dir, FLAGS.num_glosses))
    names = [v for split in ("train", "val", "test")
             for v, g in read_split(FLAGS.data_dir, split) if g in glosses]

    work = partial(process, data_dir=FLAGS.data_dir,
                   out_dir=FLAGS.landmarks_dir, task_model=FLAGS.task_model)
    with ProcessPoolExecutor(FLAGS.workers) as pool:
        for i, _ in enumerate(pool.map(work, names), 1):
            if i % 100 == 0 or i == len(names):
                logging.info("%d / %d videos", i, len(names))


if __name__ == "__main__":
    app.run(main)
