"""Minimalistic Video Swin feature extractor for a single short clip (
TorchCodec)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from absl import app
from absl import flags
from absl import logging
from torchcodec.decoders import VideoDecoder
from torchvision.models.video import Swin3D_B_Weights, swin3d_b

FLAGS = flags.FLAGS
flags.DEFINE_string("input_video", "testdata/call.mp4",
                    "Path to a short video clip.")
flags.DEFINE_string("output_dir", "output", "Output directory.")
flags.DEFINE_integer("clip_len", 32, "Number of frames sampled for the clip.")


def main(argv: list[str]) -> None:
    del argv
    video_path = Path(FLAGS.input_video)
    out_dir = Path(FLAGS.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (T, C, H, W) uint8
    # Example: (40, 3, 240, 320))
    frames = VideoDecoder(str(video_path)).get_all_frames().data
    # One dimension example: (32)
    idx = torch.linspace(0, frames.shape[0] - 1, FLAGS.clip_len).long()
    # Example: (32, 3, 240, 320)
    clip = frames[idx].float() / 255.0  # (T, C, H, W)

    # Interpolation
    # Kinetics video dataset are trained around 224x224 resolution
    # If intput isn't already 224x224 (or divisible with patch/window)
    # is a problem.
    if clip.shape[-2:] != (224, 224):
        clip = F.interpolate(clip, size=(224, 224), mode="bilinear",
                             align_corners=False)

    # Normalization
    # Scaling from [0, 255] to [0, 1]
    # Pretrained weights expect input in [0, 1]
    weights = Swin3D_B_Weights.KINETICS400_V1
    tf = weights.transforms()
    mean = torch.tensor(tf.mean).view(1, 3, 1, 1)
    std = torch.tensor(tf.std).view(1, 3, 1, 1)
    x = ((clip - mean) / std).permute(1, 0, 2, 3).unsqueeze(
        0)  # (1, C, T, H, W)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = swin3d_b(weights=weights).to(device).eval()
    model.head = torch.nn.Identity()

    with torch.inference_mode():
        feat = model(x.to(device)).squeeze(0).cpu().numpy()  # (C,)

    out_file = out_dir / f"{video_path.stem}.npy"
    np.save(out_file, feat)
    logging.info("Saved %s with shape %s", out_file, feat.shape)


if __name__ == "__main__":
    app.run(main)
