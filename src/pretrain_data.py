import errno
import hashlib
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from tokenizer import ACTION_DIM, FACTOR, HORIZON, chunk_starts, quantize


RGB_PATH = "obs/sensor_data/base_camera/rgb"
CACHE_VERSION = 1


def demo_episodes(source):
  for name, group in source.items():
    starts = list(chunk_starts(len(group["actions"])))
    if starts:
      yield name, starts


class Demos(Dataset):
  def __init__(self, path, tok):
    self.path = path
    self.tok = tok
    self.file = None
    with h5py.File(path, "r") as source:
      self.items = [(name, start) for name, starts in demo_episodes(source) for start in starts]

  def __len__(self):
    return len(self.items)

  def __getitem__(self, index):
    if self.file is None:
      self.file = h5py.File(self.path, "r")
    name, start = self.items[index]
    group = self.file[name]
    values = quantize(group["actions"][start:start + HORIZON]) - self.tok.min
    tokens = torch.tensor(self.tok.encode(values.tolist()), dtype=torch.long)
    return torch.from_numpy(group[RGB_PATH][start]), tokens


def source_identity(path):
  stat = path.stat()
  return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def write_cache(folder, path, tok):
  with h5py.File(path, "r") as source:
    episodes = list(demo_episodes(source))
    count = sum(len(starts) for _, starts in episodes)
    if not count:
      raise ValueError(f"No complete {HORIZON}-step action chunks in {path}")
    rgb = source[episodes[0][0]][RGB_PATH]
    images = np.lib.format.open_memmap(
        folder / "images.npy", mode="w+", dtype=rgb.dtype, shape=(count, *rgb.shape[1:]))
    tokens = np.lib.format.open_memmap(
        folder / "tokens.npy", mode="w+", dtype=np.int32, shape=(count, HORIZON * ACTION_DIM))
    lengths = np.empty(count, dtype=np.int32)
    offset = 0
    for name, starts in tqdm(episodes, desc="Caching demonstrations", unit="episode", mininterval=1):
      group = source[name]
      rgb = group[RGB_PATH]
      if rgb.shape[1:] != images.shape[1:] or rgb.dtype != images.dtype:
        raise ValueError(f"Inconsistent RGB shape or dtype in {name}")
      end = offset + len(starts)
      for index, frame in enumerate(starts, offset):
        images[index] = rgb[frame]
      windows = group["actions"][()][np.asarray(starts)[:, None] + np.arange(HORIZON)]
      for index, values in enumerate(quantize(windows) - tok.min, offset):
        encoded = tok.encode(values.tolist())
        tokens[index, :len(encoded)] = encoded
        lengths[index] = len(encoded)
      offset = end
    images.flush()
    tokens.flush()
    np.save(folder / "lengths.npy", lengths)


class CachedDemos(Dataset):
  def __init__(self, path, tok):
    identity = source_identity(path)
    signature = (CACHE_VERSION, identity, HORIZON, ACTION_DIM, FACTOR,
                 tok.min, tok.vocab_size, tuple(tok.vocab.items()))
    key = hashlib.sha256(repr(signature).encode()).hexdigest()[:20]
    self.folder = path.parent / ".pretrain-cache" / f"{path.stem}-{key}"
    if not self.folder.is_dir():
      self.folder.parent.mkdir(exist_ok=True)
      with tempfile.TemporaryDirectory(dir=self.folder.parent) as temp:
        building = Path(temp) / "cache"
        building.mkdir()
        write_cache(building, path, tok)
        if source_identity(path) != identity:
          raise RuntimeError(f"Demonstrations changed while caching {path}")
        try:
          building.rename(self.folder)
        except OSError as error:
          if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not self.folder.is_dir():
            raise
    self.lengths = np.load(self.folder / "lengths.npy")
    self.images = self.tokens = None

  def __len__(self):
    return len(self.lengths)

  def __getitem__(self, index):
    if self.images is None:
      # Copy-on-write maps can be wrapped by Torch without making the cache writable.
      self.images = np.load(self.folder / "images.npy", mmap_mode="c")
      self.tokens = np.load(self.folder / "tokens.npy", mmap_mode="c")
    image = torch.from_numpy(self.images[index])
    tokens = torch.from_numpy(self.tokens[index, :self.lengths[index]])
    return image, tokens


class LengthBatches(Sampler):
  def __init__(self, lengths, batch_size):
    self.lengths = lengths
    self.batch_size = batch_size

  def __len__(self):
    return (len(self.lengths) + self.batch_size - 1) // self.batch_size

  def __iter__(self):
    indices = torch.randperm(len(self.lengths)).numpy()
    full_count = len(indices) // self.batch_size * self.batch_size
    full, tail = indices[:full_count], indices[full_count:]
    # A fresh permutation randomizes ties and the incomplete batch each epoch.
    sorted_indices = full[np.argsort(self.lengths[full], kind="stable")]
    batches = sorted_indices.reshape((-1, self.batch_size))
    for batch in torch.randperm(len(batches)).tolist():
      yield batches[batch].tolist()
    if tail.size:
      yield tail.tolist()


def collate(batch, pad_id):
  images, tokens = zip(*batch)
  return torch.stack(images), pad_sequence(tokens, batch_first=True, padding_value=pad_id).long()
