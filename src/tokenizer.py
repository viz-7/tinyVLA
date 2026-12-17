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
  def train_bpe(self, chunks: list, mi, ma):
    vocab = {}
    curId = ma - mi + 1
    self.min = mi
    for merge in tqdm(range(self.num_of_merges), desc="Training BPE"):
      localPairs = {}
      for chunk in chunks:
        for i in range(len(chunk)-1):
          pair = (chunk[i], chunk[i+1])
          if pair in localPairs: localPairs[pair] += 1
          else: localPairs[pair] = 1
      if not localPairs: break
      highest_key, highest_value = max(localPairs.items(), key=lambda item: item[1])
      mergeId = curId
      vocab[highest_key] = mergeId
      curId += 1
      for chunk_index in range(len(chunks)):
        new_chunk = []
        chunk = chunks[chunk_index]
        i = 0
        while i < len(chunk):
          if i + 1 < len(chunk) and (chunk[i], chunk[i + 1]) == highest_key:
            new_chunk.append(mergeId)
            i += 2
          else:
            new_chunk.append(chunk[i])
            i += 1
        chunks[chunk_index] = new_chunk
    self.vocab = vocab
    self.curId = curId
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

def quantize(actions):
  return np.rint(dct(actions, axis=0, norm="ortho") / FACTOR).astype(np.int64).ravel()


class _TokenizerUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module == "__main__" and name == "FAST":
      return FAST
    return super().find_class(module, name)


def load_tokenizer(path):
  with Path(path).open("rb") as file:
    return _TokenizerUnpickler(file).load()


def demo_file(require_tokenizer=False):
  for path in sorted(Path("demos").rglob("*.h5")):
    if not require_tokenizer or path.with_suffix(".pkl").is_file():
      return path
  raise FileNotFoundError("No matching demonstration file found under demos/")


def build_tokenizer(file=None):
  file = Path(file) if file else demo_file()
  chunks = []
  with h5py.File(file) as source:
    for name in source:
      actions = source[name]["actions"][()]
      for start in range(0, len(actions) - HORIZON + 1, HORIZON):
        chunks.append(quantize(actions[start:start + HORIZON]).tolist())
  if not chunks: raise ValueError(f"No complete {HORIZON}-step action chunks in {file}")
  mi = min(min(chunk) for chunk in chunks)
  ma = max(max(chunk) for chunk in chunks)
  chunks = [[token - mi for token in chunk] for chunk in chunks]
  original_size = sum(map(len, chunks))
  fast = FAST(NUM_OF_MERGES)
  fast.train_bpe(chunks, mi, ma)
  compression = 100 * (1 - sum(map(len, chunks)) / original_size)
  print(f"Compression: {compression:.2f}%\nVocab size: {fast.vocab_size}")
  with open(file.with_suffix(".pkl"), "wb") as output: pickle.dump(fast, output)
  return fast

if __name__ == "__main__":
  # Pickle the importable tokenizer.FAST class when invoked as a script.
  from tokenizer import build_tokenizer as build
  build()
