"""Logs the model's top predictions for one video."""

from pathlib import Path

import torch
from absl import app, flags, logging
from torchvision.models.video import swin3d_t

# Importing this also defines --data_dir and --checkpoint.
from train_asl_citizen import Signs, read_split

FLAGS = flags.FLAGS

"""
This is how to find a correct file with a know glass:

python -c "
import csv, torch
known = set(torch.load('output/best.pt', map_location='cpu')['glosses'])
rows = list(csv.reader(open('datasets/ASL_Citizen/splits/val.csv')))[1:]
for r in [r for r in rows if r[2].strip() in known][:10]: print(r[1], r[2])
"
Other files:
1168308255535373-ART.mp4 
10395284407442906-AIRPLANE.mp4
"""

flags.DEFINE_string("video", "10395284407442906-AIRPLANE.mp4",
                    "A path, or a file name in videos/.")
flags.DEFINE_integer("top_k", 5, "Predictions to log.")


def main(argv):
    del argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    path = Path(FLAGS.video)
    if not path.is_file():
        path = Path(FLAGS.data_dir) / "videos" / FLAGS.video
    if not path.is_file():
        raise app.UsageError(f"Video not found: {FLAGS.video}")

    saved = torch.load(FLAGS.checkpoint, map_location="cpu")
    glosses = saved["glosses"]
    model = swin3d_t()  # The checkpoint supplies all the weights.
    model.head = torch.nn.Linear(model.head.in_features, len(glosses))
    model.load_state_dict(saved["model"])
    model.to(device).eval()

    # Same preprocessing as validation, applied to this one file.
    data = Signs("test", {})
    data.items = [(path.resolve(), 0)]
    clip, _ = data[0]

    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        logits = model(clip.unsqueeze(0).to(device))
    probs = logits.float().softmax(-1)[0].cpu()

    logging.info("Video: %s", path)
    top = probs.topk(min(FLAGS.top_k, len(glosses)))
    for rank, (p, i) in enumerate(zip(top.values, top.indices), 1):
        logging.info("%d. %-20s %.3f", rank, glosses[i], p)

    # If the file belongs to the dataset, also log the correct answer
    for split in ("train", "val", "test"):
        for name, gloss in read_split(split):
            if name == path.name:
                note = "" if gloss in glosses else " (not a trained sign)"
                logging.info("Truth: %s [%s split]%s", gloss, split, note)


if __name__ == "__main__":
    app.run(main)
