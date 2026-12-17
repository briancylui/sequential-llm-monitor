"""Autoregressive pixel models for the image extension.

Images are binarized and read in raster order, so an image is a stream of
784 tokens from the vocabulary {0, 1}. A model predicts each pixel from a set
of causal neighbors (already generated pixels), the digit class and a coarse
row band. The conditional probabilities are smoothed counts, so models are
built by counting, with no gradient training. Different neighbor sets give a
premium model P, a cheaper model Q and a surrogate.
"""

from __future__ import annotations

import gzip
from collections.abc import Sequence
from pathlib import Path

import numpy as np

SIDE = 28
P_OFFSETS = ((0, -1), (0, -2), (0, -3), (-1, -2), (-1, -1), (-1, 0), (-1, 1),
             (-1, 2), (-2, -1), (-2, 0), (-2, 1))
Q_OFFSETS = ((0, -1), (-1, -1), (-1, 0), (-1, 1))
S_OFFSETS = ((0, -1), (0, -2), (-1, 0), (-2, 0), (-1, -1), (-1, 1))


def load_mnist(folder: str | Path = "data/mnist") -> tuple[np.ndarray,
                                                            np.ndarray]:
  """Returns binarized training images (n, 28, 28) and labels (n,)."""
  folder = Path(folder)
  with gzip.open(folder / "train-images-idx3-ubyte.gz") as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, SIDE,
                                                                   SIDE)
  with gzip.open(folder / "train-labels-idx1-ubyte.gz") as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8)
  return (images > 127).astype(np.uint8), labels.astype(np.int64)


class PixelModel:
  """Context-table autoregressive model over binary pixels."""

  def __init__(self, offsets: Sequence[tuple[int, int]], name: str,
               smoothing: float = 0.5):
    self.offsets = tuple(offsets)
    self.name = name
    self.smoothing = smoothing
    self.prob_one = None

  def contexts(self, padded: np.ndarray, row: int, col: int,
               labels: np.ndarray) -> np.ndarray:
    """Context index for pixel (row, col) of each padded image."""
    idx = labels * 4 + row // 7
    for dr, dc in self.offsets:
      idx = idx * 2 + padded[:, row + 2 + dr, col + 3 + dc]
    return idx

  @property
  def n_contexts(self) -> int:
    return 40 * 2 ** len(self.offsets)

  def fit(self, images: np.ndarray, labels: np.ndarray) -> "PixelModel":
    """Estimates P(pixel = 1 | context) by smoothed counting."""
    padded = np.pad(images, ((0, 0), (2, 0), (3, 3)))
    ones = np.zeros(self.n_contexts)
    total = np.zeros(self.n_contexts)
    for r in range(SIDE):
      for c in range(SIDE):
        ctx = self.contexts(padded, r, c, labels)
        ones += np.bincount(ctx, weights=images[:, r, c],
                            minlength=self.n_contexts)
        total += np.bincount(ctx, minlength=self.n_contexts)
    self.prob_one = (ones + self.smoothing) / (total + 2 * self.smoothing)
    return self

  def log_prob_one(self, padded: np.ndarray, row: int, col: int,
                   labels: np.ndarray) -> np.ndarray:
    return np.log(self.prob_one[self.contexts(padded, row, col, labels)])


def sample_and_score(models: dict, source_of: np.ndarray,
                     labels: np.ndarray, seed: int = 0) -> dict:
  """Samples images pixel by pixel and scores every pixel under each model.

  Args:
    models: Dict name -> fitted PixelModel; must contain "p" and "q".
    source_of: Array (n_images, 784) with 1 where Q generates the pixel.
    labels: Digit class of each image (the prompt).
    seed: Random seed.

  Returns:
    Dict with ``pixels`` (n, 784) and, per model name, ``log_<name>`` (the
    log-probability of the sampled pixel) and ``p1_<name>`` (P(pixel = 1)).
  """
  rng = np.random.default_rng(seed)
  n = len(labels)
  padded = np.zeros((n, SIDE + 2, SIDE + 6), dtype=np.int64)
  out = {"pixels": np.zeros((n, SIDE * SIDE), dtype=np.uint8)}
  for name in models:
    out[f"log_{name}"] = np.zeros((n, SIDE * SIDE))
    out[f"p1_{name}"] = np.zeros((n, SIDE * SIDE))
  for r in range(SIDE):
    for c in range(SIDE):
      t = r * SIDE + c
      p1 = {k: np.exp(m.log_prob_one(padded, r, c, labels))
            for k, m in models.items()}
      prob = np.where(source_of[:, t] == 1, p1["q"], p1["p"])
      x = (rng.random(n) < prob).astype(np.int64)
      padded[:, r + 2, c + 3] = x
      out["pixels"][:, t] = x
      for k, v in p1.items():
        out[f"p1_{k}"][:, t] = v
        out[f"log_{k}"][:, t] = np.log(np.where(x == 1, v, 1.0 - v))
  return out
