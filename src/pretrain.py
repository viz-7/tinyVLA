from pathlib import Path
import os
import tempfile

import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model import Config, VLA
from tokenizer import HORIZON, demo_file, load_tokenizer, quantize

EPOCHS = 500
SAVE_EVERY = 10
LR = 3e-4


class Demos(Dataset):
  def __init__(self, path, tok):
    self.file = h5py.File(path)
    self.tok = tok
    self.items = [(name, start) for name in self.file for start in range(0, len(self.file[name]["actions"]) - HORIZON + 1, HORIZON)]

  def __len__(self): return len(self.items)

  def __getitem__(self, index):
    name, start = self.items[index]
    group = self.file[name]
    actions = group["actions"][start:start + HORIZON]
    values = quantize(actions) - self.tok.min
    tokens = torch.tensor(self.tok.encode(values.tolist()) + [self.tok.eos_id], dtype=torch.long)
    image = torch.from_numpy(group["obs/sensor_data/base_camera/rgb"][start])
    return image, tokens


def collate(batch, pad_id):
  images, tokens = zip(*batch)
  return torch.stack(images), pad_sequence(tokens, batch_first=True, padding_value=pad_id)


def save_checkpoint(model, optimizer, epoch, step, **metrics):
  checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, **metrics}
  with tempfile.NamedTemporaryFile(dir=".", delete=False) as file:
    path = Path(file.name)
  try:
    torch.save(checkpoint, path)
    os.replace(path, "vla.pt")
  finally:
    path.unlink(missing_ok=True)


def main():
  data = demo_file(require_tokenizer=True)
  tok = load_tokenizer(data.with_suffix(".pkl"))
  loader = DataLoader(Demos(data, tok), batch_size=64, shuffle=True,
                      collate_fn=lambda batch: collate(batch, tok.pad_id))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model = VLA(tok, Config()).to(device)
  compiled = torch.compile(model, dynamic=True)
  optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
  completed_epoch = 0
  last_saved_step = 0
  step = 0
  try:
    with SummaryWriter() as writer:
      for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        total_tokens = 0
        bar = tqdm(loader, desc=f"Epoch {epoch}")
        for image, tokens in bar:
          token_count = (tokens != tok.pad_id).sum().item()
          image, tokens = image.to(device), tokens.to(device)
          logits = compiled(tokens[:, :-1], compiled.encoder_img(image))
          loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten(), ignore_index=tok.pad_id)
          optimizer.zero_grad(set_to_none=True)
          loss.backward()
          optimizer.step()
          step += 1
          batch_loss = loss.item()
          total_loss += batch_loss * token_count
          total_tokens += token_count
          writer.add_scalar("loss/step", batch_loss, step)
          bar.set_postfix(loss=f"{batch_loss:.4f}")
        epoch_loss = total_loss / total_tokens
        writer.add_scalar("loss/epoch", epoch_loss, epoch)
        completed_epoch = epoch
        if epoch % SAVE_EVERY == 0 or epoch == EPOCHS:
          save_checkpoint(model, optimizer, epoch, step, loss=epoch_loss)
          last_saved_step = step
  except KeyboardInterrupt:
    print("\nInterrupted")
    if step != last_saved_step:
      save_checkpoint(model, optimizer, completed_epoch, step)


if __name__ == "__main__": main()
