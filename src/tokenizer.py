import h5py
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
from scipy.fft import dct

class FAST:
  def __init__(self, merges) -> None:
    self.num_of_merges = merges
    self.vocab = {}
    self.min = None
  @property
  def eos_id(self):
    """Token reserved for the end of an action trajectory."""
    return self.curId

  @property
  def pad_id(self):
    """Token reserved for padding variable-length encoded trajectories."""
    return self.curId + 1

  @property
  def vocab_size(self):
    return self.curId + 2

  def train_bpe(self, chunks, mi, ma):
    self.min = int(mi)
    self.curId = int(ma) - self.min + 1
    self.vocab = {}
    # A separator keeps adjacent action windows independent during merges.
    separator = self.curId + self.num_of_merges
    base = separator + 1
    if isinstance(chunks, list):
      tokens = np.array([v for row in chunks for v in (*row, separator)], dtype=np.int64)
    else:
      tokens = np.full((len(chunks), chunks.shape[1] + 1), separator, dtype=np.int64)
      tokens[:, :-1] = chunks
      tokens = tokens.ravel()
    for _ in tqdm(range(self.num_of_merges), desc="Training BPE"):
      # Pack each pair as one integer. Exclude pairs touching a separator.
      pairs = tokens[:-1] * base + tokens[1:]
      pairs[(tokens[:-1] == separator) | (tokens[1:] == separator)] = separator
      if not pairs.size: break
      if base <= 3000:
        counts = np.bincount(pairs, minlength=base)
        counts[separator] = 0
        # Take the first occurrence to preserve the original tie break.
        best = pairs[counts[pairs].argmax()]
      else:
        # Avoid a dense quadratic histogram for wide coefficient ranges.
        ids, first, counts = np.unique(pairs, return_index=True, return_counts=True)
        counts[ids == separator] = 0
        best = pairs[first[counts == counts.max()].min()]
      if best == separator: break
      left, right = divmod(int(best), base)
      positions = np.flatnonzero(pairs == best)
      if left == right:
        # For a run of identical tokens, merge from the left without overlap.
        starts = np.r_[True, np.diff(positions) != 1]
        offsets = np.arange(len(positions))
        run_start = np.maximum.accumulate(np.where(starts, offsets, 0))
        positions = positions[(offsets - run_start) % 2 == 0]
      self.vocab[left, right] = self.curId
      tokens[positions] = self.curId
      tokens = np.delete(tokens, positions + 1)
      self.curId += 1
    if isinstance(chunks, list):
      chunks[:] = [row[:-1].tolist() for row in np.split(tokens, np.flatnonzero(tokens == separator) + 1)[:-1]]
    return len(tokens) - len(chunks)

  def encode(self, chunk) -> list:
    chunk = list(chunk)
    base_size = self.curId - len(self.vocab)
    if any(value < 0 or value >= base_size for value in chunk):
      raise ValueError("Coefficient outside the tokenizer's trained range")
    while len(chunk) > 1:
      # Training assigns lower IDs to earlier merges.
      rank = min((self.vocab.get(pair, self.curId) for pair in zip(chunk, chunk[1:])), default=self.curId)
      if rank == self.curId: break
      merged = []
      i = 0
      while i < len(chunk):
        if i + 1 < len(chunk) and self.vocab.get((chunk[i], chunk[i + 1])) == rank:
          merged.append(rank)
          i += 2
        else:
          merged.append(chunk[i])
          i += 1
      chunk = merged
    return chunk
  def decode(self, chunk) -> list:
    values = []
    pairs = {value: key for key, value in self.vocab.items()}
    for token in chunk:
      if token == self.eos_id: break
      if token == self.pad_id: continue
      pending = [token]
      while pending:
        value = pending.pop()
        if value in pairs:
          left, right = pairs[value]
          pending.extend((right, left))
        else:
          values.append(value)
    return values

FACTOR = 0.01
NUM_OF_MERGES = 500
HORIZON = 10
ACTION_DIM = 8


def chunk_starts(length):
  yield from range(0, length - HORIZON + 1, HORIZON)
  if length >= HORIZON and length % HORIZON:
    yield length - HORIZON


def quantize(actions):
  coeffs = dct(actions, axis=-2, norm="ortho")
  return np.rint(coeffs / FACTOR).astype(np.int32).reshape(*actions.shape[:-2], -1)


class _TokenizerUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module == "__main__" and name == "FAST":
      return FAST
    return super().find_class(module, name)


def load_tokenizer(path):
  with Path(path).open("rb") as file:
    return _TokenizerUnpickler(file).load()


def demo_file(require_tokenizer=False):
  # The merged dataset can coexist with smaller worker shards.
  path = max(Path("demos").rglob("*.h5"), key=lambda p: p.stat().st_size, default=None)
  if path is None:
    raise FileNotFoundError("No demonstration file found under demos/")
  if require_tokenizer and not path.with_suffix(".pkl").is_file():
    raise FileNotFoundError(f"Run src/tokenizer.py to train the tokenizer for {path}")
  return path


def build_tokenizer(file=None):
  file = Path(file) if file else demo_file()
  print(f"Training tokenizer on {file}")
  batches = []
  with h5py.File(file) as source:
    for group in tqdm(source.values(), total=len(source), desc="Reading episodes"):
      actions = group["actions"][()]
      starts = np.fromiter(chunk_starts(len(actions)), dtype=np.intp)
      if starts.size:
        windows = actions[starts[:, None] + np.arange(HORIZON)]
        batches.append(quantize(windows))
    print(f"Using {sum(map(len, batches)):,} chunks from {len(batches):,}/{len(source):,} episodes")
  if not batches: raise ValueError(f"No complete {HORIZON}-step action chunks in {file}")
  chunks = np.concatenate(batches)
  mi, ma = int(chunks.min()), int(chunks.max())
  chunks -= mi
  fast = FAST(NUM_OF_MERGES)
  encoded_size = fast.train_bpe(chunks, mi, ma)
  compression = 100 * (1 - encoded_size / chunks.size)
  print(f"Compression: {compression:.2f}%\nVocab size: {fast.vocab_size}")
  with open(file.with_suffix(".pkl"), "wb") as output: pickle.dump(fast, output)
  return fast

if __name__ == "__main__":
  # Pickle the importable tokenizer.FAST class when invoked as a script.
  from tokenizer import build_tokenizer as build
  build()
