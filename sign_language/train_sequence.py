"""Step 2: a small sequence model (GRU or Transformer) on the landmarks.

2.1M parameters
Test top1=0.879 top10=0.980
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from absl import app, flags, logging
from torch import nn
from torch.utils.data import DataLoader, Dataset

from extract_landmarks import read_split, select_glosses

FLAGS = flags.FLAGS
flags.DEFINE_enum("model", "gru", ["gru", "transformer"], "Sequence model.")
flags.DEFINE_string("checkpoint", None, "Default: output/seq_<model>.pt")
flags.DEFINE_integer("epochs", 60, "Total epochs.")
flags.DEFINE_bool("evaluate", False, "Score the checkpoint on the test split.")

SEQ_LEN = 64
FEATURES = 49 * 2 + 42 * 2 + 2
# Mirroring: swap left and right shoulders, elbows, wrists and hands.
MIRROR = [0, 2, 1, 4, 3, 6, 5, *range(28, 49), *range(7, 28)]


def to_features(points, train):
    """(T, 49, 2) pixel coordinates to (SEQ_LEN, FEATURES)."""
    n = len(points)
    offset = np.random.rand(SEQ_LEN) if train else 0.5
    idx = ((np.arange(SEQ_LEN) + offset) * n / SEQ_LEN).astype(int)
    p = points[idx.clip(max=n - 1)].copy()

    # Center on the shoulders and divide by shoulder width, so the signer's
    # position and distance from the camera don't matter.
    shoulders = p[:, 1:3]
    seen = ~np.isnan(shoulders).any(axis=(1, 2))
    if seen.any():
        center = shoulders[seen].mean(axis=(0, 1))
        width = np.linalg.norm(
            shoulders[seen, 0] - shoulders[seen, 1], axis=-1).mean()
        p = (p - center) / max(width, 1.0)
    else:
        p[:] = np.nan

    if train:
        if np.random.rand() < 0.5:  # Mimics the other dominant hand.
            p = p[:, MIRROR] * np.array([-1, 1], dtype=np.float32)
        a = np.random.uniform(-0.2, 0.2)
        rotate = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = p @ rotate * np.random.uniform(0.9, 1.1)

    # Hand shape relative to its own wrist, plus "was this hand found?".
    left, right = p[:, 7:28], p[:, 28:49]
    shape = np.concatenate([left - left[:, :1], right - right[:, :1]], axis=1)
    found = np.stack([~np.isnan(left[:, 0, 0]), ~np.isnan(right[:, 0, 0])], 1)
    x = np.concatenate(
        [p.reshape(SEQ_LEN, -1), shape.reshape(SEQ_LEN, -1), found], axis=1)
    return torch.from_numpy(np.nan_to_num(x).astype(np.float32))


class Landmarks(Dataset):

    def __init__(self, split, labels, train=False):
        root = Path(FLAGS.landmarks_dir)
        # Everything fits in RAM. A missing file means extraction isn't done.
        self.items = [(np.load(root / f"{Path(v).stem}.npy"), labels[g])
                      for v, g in read_split(FLAGS.data_dir, split)
                      if g in labels]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        points, label = self.items[i]
        return to_features(points, self.train), label


class SequenceClassifier(nn.Module):

    def __init__(self, kind, num_signs, dim=256):
        super().__init__()
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(FEATURES, dim), nn.LayerNorm(dim),
                                   nn.GELU(), nn.Dropout(0.2))
        if kind == "gru":
            self.encoder = nn.GRU(dim, dim, num_layers=2, batch_first=True,
                                  bidirectional=True, dropout=0.3)
            out_dim = 2 * dim
        else:
            self.position = nn.Parameter(0.02 * torch.randn(1, SEQ_LEN, dim))
            layer = nn.TransformerEncoderLayer(
                dim, nhead=4, dim_feedforward=4 * dim, dropout=0.2,
                activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=4, enable_nested_tensor=False)
            out_dim = dim
        self.head = nn.Sequential(nn.LayerNorm(out_dim), nn.Dropout(0.3),
                                  nn.Linear(out_dim, num_signs))

    def forward(self, x):  # (B, SEQ_LEN, FEATURES) -> (B, num_signs)
        x = self.embed(x)
        if self.kind == "gru":
            x, _ = self.encoder(x)
        else:
            x = self.encoder(x + self.position)
        return self.head(x.mean(dim=1))  # Average over time.


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    top1 = top10 = total = 0
    for x, y in data:
        logits = model(x.to(device)).cpu()
        hits = logits.topk(min(10, logits.shape[1])).indices == y[:, None]
        top1 += hits[:, 0].sum().item()
        top10 += hits.any(1).sum().item()
        total += len(y)
    return top1 / total, top10 / total


def main(argv):
    del argv
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = Path(FLAGS.checkpoint or f"output/seq_{FLAGS.model}.pt")

    glosses = select_glosses(FLAGS.data_dir, FLAGS.num_glosses)
    kind = FLAGS.model
    if FLAGS.evaluate:
        saved = torch.load(checkpoint, map_location="cpu")
        glosses, kind = saved["glosses"], saved["kind"]
    labels = {g: i for i, g in enumerate(glosses)}
    model = SequenceClassifier(kind, len(glosses)).to(device)
    logging.info("Parameters: %.1fM",
                 sum(p.numel() for p in model.parameters()) / 1e6)

    if FLAGS.evaluate:
        model.load_state_dict(saved["model"])
        test = DataLoader(Landmarks("test", labels), batch_size=64)
        logging.info("Test top1=%.3f top10=%.3f",
                     *evaluate(model, test, device))
        return

    train = DataLoader(Landmarks("train", labels, train=True), batch_size=64,
                       shuffle=True, num_workers=4)
    val = DataLoader(Landmarks("val", labels), batch_size=64)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3 if kind == "gru" else 5e-4,
        total_steps=FLAGS.epochs * len(train))

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(FLAGS.epochs):
        model.train()
        total_loss = 0.0
        for x, y in train:
            loss = F.cross_entropy(model(x.to(device)), y.to(device),
                                   label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        top1, top10 = evaluate(model, val, device)
        logging.info("epoch %d loss=%.3f val top1=%.3f top10=%.3f", epoch,
                     total_loss / len(train), top1, top10)
        if top1 > best:
            best = top1
            torch.save({"model": model.state_dict(), "glosses": glosses,
                        "kind": kind}, checkpoint)


if __name__ == "__main__":
    app.run(main)
