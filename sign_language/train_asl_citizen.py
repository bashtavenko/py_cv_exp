"""
Minimal Video Swin fine-tuning on ASL Citizen (sized for a 12 GB GPU).
This is ISL (Isolated Sign Recognition).

83,399 videos
2,731 glosses
52 signers

Top-1 accuracy 0.728
Top-10 accuracy 0.975
Picks the right sign about 73% of the time on signers it never trained on
the highest-ranked prediction and top 10 (almost always) is 97%.
"""

import csv
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from absl import app, flags, logging
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import VideoDecoder
from torchvision.models.swin_transformer import SwinTransformerBlock
from torchvision.models.video import Swin3D_T_Weights, swin3d_t

FLAGS = flags.FLAGS
flags.DEFINE_string("data_dir", "datasets/ASL_Citizen",
                    "Has splits/ and videos/.")
flags.DEFINE_string("checkpoint", "output/best.pt", "Best model so far.")
flags.DEFINE_integer("num_glosses", 100, "Signs to train on; 0 means all.")
flags.DEFINE_integer("epochs", 20, "Total epochs.")
flags.DEFINE_integer("freeze_epochs", 3, "Epochs that train only the head.")
flags.DEFINE_integer("batch_size", 4, "Clips per step.")
flags.DEFINE_integer("accum", 8, "Steps per optimizer update.")
flags.DEFINE_bool("evaluate", False, "Score the checkpoint on the test split.")

CLIP_LEN = 32
SIZE = 224


def read_split(name):
    """Returns (video file, gloss) pairs."""
    with open(Path(FLAGS.data_dir) / "splits" / f"{name}.csv") as f:
        rows = list(csv.reader(f))[1:]  # Skip header.
    return [(r[1], r[2].strip()) for r in rows]


class Signs(Dataset):

    def __init__(self, split, labels, train=False):
        self.items = [(v, labels[g]) for v, g in read_split(split)
                      if g in labels]
        self.train = train
        tf = Swin3D_T_Weights.KINETICS400_V1.transforms()
        self.mean = torch.tensor(tf.mean).view(1, 3, 1, 1)
        self.std = torch.tensor(tf.std).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, label = self.items[i]
        video = VideoDecoder(str(Path(FLAGS.data_dir) / "videos" / name))
        n = video.metadata.num_frames

        # One frame per equal segment: random in training, middle otherwise.
        offset = torch.rand(CLIP_LEN) if self.train else 0.5
        idx = ((torch.arange(CLIP_LEN) + offset) * n / CLIP_LEN).long()
        idx = idx.clamp(max=n - 1)
        x = video.get_frames_at(indices=idx.tolist()).data.float() / 255.0

        # Pad to a square, so hands are neither squashed nor cut off.
        h, w = x.shape[-2:]
        side = max(h, w)
        left, top = (side - w) // 2, (side - h) // 2
        x = F.pad(x, (left, side - w - left, top, side - h - top))

        if self.train:  # Same random change for every frame of a clip.
            crop = int(side * (0.85 + 0.15 * torch.rand(1).item()))
            y0, x0 = torch.randint(0, side - crop + 1, (2,)).tolist()
            x = x[..., y0:y0 + crop, x0:x0 + crop]
            x = (x * (0.8 + 0.4 * torch.rand(1))).clamp(0, 1)
            if torch.rand(1) < 0.5:
                x = x.flip(-1)  # Mimics the other dominant hand.

        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear",
                          align_corners=False)
        x = (x - self.mean) / self.std
        return x.permute(1, 0, 2, 3), label  # (C, T, H, W)


def loader(dataset, train=False):
    return DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=train,
                      num_workers=6, pin_memory=True)


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    top1 = top10 = total = 0
    for x, y in data:
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x.to(device))
        k = min(10, logits.shape[1])
        hits = logits.topk(k).indices.cpu() == y[:, None]
        top1 += hits[:, 0].sum().item()
        top10 += hits.any(1).sum().item()
        total += len(y)
    return top1 / total, top10 / total


def main(argv):
    del argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    glosses = sorted({g for _, g in read_split("train")})
    if FLAGS.num_glosses:
        glosses = glosses[:FLAGS.num_glosses]
    if FLAGS.evaluate:
        saved = torch.load(FLAGS.checkpoint, map_location="cpu")
        glosses = saved["glosses"]
    labels = {g: i for i, g in enumerate(glosses)}

    model = swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1)
    model.head = torch.nn.Linear(model.head.in_features, len(glosses))
    model.to(device)

    # Gradient checkpointing: recompute each block's activations during the
    # backward pass instead of storing them. Slower, but uses much less memory.
    for block in model.modules():
        if isinstance(block, SwinTransformerBlock):
            block.forward = partial(checkpoint, block.forward,
                                    use_reentrant=False)

    if FLAGS.evaluate:
        model.load_state_dict(saved["model"])
        test = loader(Signs("test", labels))
        logging.info("Test top1=%.3f top10=%.3f",
                     *evaluate(model, test, device))
        return

    train = loader(Signs("train", labels, train=True), train=True)
    val = loader(Signs("val", labels))

    backbone = [p for n, p in model.named_parameters()
                if not n.startswith("head.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 3e-5},
         {"params": model.head.parameters(), "lr": 3e-4}],
        weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, FLAGS.epochs)

    Path(FLAGS.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(FLAGS.epochs):
        frozen = epoch < FLAGS.freeze_epochs
        for p in backbone:
            p.requires_grad = not frozen
        model.train(not frozen)  # Frozen backbone also turns off its dropout.

        total_loss = 0.0
        for step, (x, y) in enumerate(train, 1):
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x.to(device)), y.to(device),
                                       label_smoothing=0.1)
            (loss / FLAGS.accum).backward()
            total_loss += loss.item()
            if step % FLAGS.accum == 0 or step == len(train):
                optimizer.step()
                optimizer.zero_grad()
        scheduler.step()

        top1, top10 = evaluate(model, val, device)
        logging.info("epoch %d loss=%.3f val top1=%.3f top10=%.3f", epoch,
                     total_loss / len(train), top1, top10)
        if top1 > best:
            best = top1
            torch.save({"model": model.state_dict(), "glosses": glosses},
                       FLAGS.checkpoint)


if __name__ == "__main__":
    app.run(main)
