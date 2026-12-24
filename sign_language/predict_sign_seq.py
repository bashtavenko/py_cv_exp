"""
Logs the landmark model's top predictions for one video.

This model is very confident in its predictions.
"""

from pathlib import Path

import numpy as np
import torch
from absl import app, flags, logging

# Importing these also defines --data_dir, --task_model, --model, --checkpoint.
from extract_landmarks import extract, read_split
from train_sequence import SequenceClassifier, to_features

FLAGS = flags.FLAGS
flags.DEFINE_string("video", "10395284407442906-AIRPLANE.mp4",
                    "A path, or a file name in videos/.",
                    )
flags.DEFINE_integer("top_k", 5, "Predictions to log.")


def main(argv):
    del argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    path = Path(FLAGS.video)
    if not path.is_file():
        path = Path(FLAGS.data_dir) / "videos" / FLAGS.video
    if not path.is_file():
        raise app.UsageError(f"Video not found: {FLAGS.video}")
    if not Path(FLAGS.task_model).is_file():
        raise app.UsageError(f"Missing {FLAGS.task_model}")

    checkpoint = FLAGS.checkpoint or f"output/seq_{FLAGS.model}.pt"
    saved = torch.load(checkpoint, map_location="cpu")
    glosses = saved["glosses"]
    model = SequenceClassifier(saved["kind"], len(glosses))
    model.load_state_dict(saved["model"])
    model.to(device).eval()

    # Step 1: landmarks straight from the video, not from the saved .npy.
    points = extract(path, FLAGS.task_model)
    for name, hand in (("left", points[:, 7:28]), ("right", points[:, 28:])):
        found = (~np.isnan(hand[:, 0, 0])).mean()
        logging.info("%s hand found in %.0f%% of frames", name, 100 * found)

    # Step 2: the same features as validation, then classify.
    x = to_features(points, train=False).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = model(x).softmax(-1)[0].cpu()

    logging.info("Video: %s (%d frames)", path, len(points))
    top = probs.topk(min(FLAGS.top_k, len(glosses)))
    for rank, (p, i) in enumerate(zip(top.values, top.indices), 1):
        logging.info("%d. %-20s %.3f", rank, glosses[i], p)

    # If the file belongs to the dataset, also log the correct answer.
    for split in ("train", "val", "test"):
        for name, gloss in read_split(FLAGS.data_dir, split):
            if name == path.name:
                note = "" if gloss in glosses else " (not a trained sign)"
                logging.info("Truth: %s [%s split]%s", gloss, split, note)


if __name__ == "__main__":
    app.run(main)
