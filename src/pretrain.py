import argparse
from functools import partial
from pathlib import Path
import time
import os
import signal
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model import Config, VLA
from pretrain_data import CachedDemos, Demos, LengthBatches, collate
from tokenizer import HORIZON, demo_file, load_tokenizer

EPOCHS = 500
SAVE_EVERY = 50
LR = 3e-4
LOG_EVERY = 50


def save_checkpoint(model, optimizer, epoch, step, **metrics):
  checkpoint = {**model.checkpoint(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, **metrics}
  with tempfile.NamedTemporaryFile(dir=".", delete=False) as file:
    path = Path(file.name)
  try:
    torch.save(checkpoint, path)
    os.replace(path, "vla.pt")
    print(f"Saved vla.pt at epoch {epoch}, step {step}")
  finally:
    path.unlink(missing_ok=True)


def grad_norm(module):
  return torch.nn.utils.get_total_norm([p.grad for p in module.parameters() if p.grad is not None])


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--batch-size", type=int, default=64)
  parser.add_argument("--epochs", type=int, default=EPOCHS, help="Total target epochs, including completed epochs.")
  parser.add_argument("--resume", type=Path, nargs="?", const=Path("vla.pt"),
                      help="Resume from a pretraining checkpoint. Defaults to vla.pt when passed without a path.")
  parser.add_argument("--num-workers", type=int, default=4, help="Loader processes. Use 0 for synchronous loading.")
  parser.add_argument("--no-cache", action="store_true", help="Read demonstrations directly from HDF5.")
  args = parser.parse_args()
  if args.batch_size < 1 or args.epochs < 1:
    parser.error("--batch-size and --epochs must be positive")
  if args.num_workers < 0:
    parser.error("--num-workers must be nonnegative")
  data = demo_file(require_tokenizer=True)
  tok = load_tokenizer(data.with_suffix(".pkl"))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  pin_memory = device.type == "cuda"
  model = VLA(tok, Config()).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
  completed_epoch = step = 0
  if args.resume is not None:
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
    model.load_checkpoint(checkpoint)
    optimizer.load_state_dict(checkpoint["optimizer"])
    completed_epoch = checkpoint["epoch"]
    if checkpoint.get("interrupted"):
      # Older interrupted checkpoints recorded the active epoch.
      completed_epoch = checkpoint.get("completed_epoch", completed_epoch - 1)
    step = checkpoint["step"]
    del checkpoint
    if completed_epoch >= args.epochs:
      print(f"{args.resume} has completed {completed_epoch} epochs (target: {args.epochs}).")
      return
    print(f"Resuming from {args.resume} at epoch {completed_epoch + 1}, step {step}")
  last_saved_step = step
  dataset = Demos(data, tok) if args.no_cache else CachedDemos(data, tok)
  if not len(dataset):
    raise ValueError(f"No complete {HORIZON}-step action chunks in {data}")
  loader_options = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                        pin_memory=pin_memory, collate_fn=partial(collate, pad_id=tok.pad_id))
  if args.no_cache:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, **loader_options)
  else:
    loader = DataLoader(dataset, batch_sampler=LengthBatches(dataset.lengths, args.batch_size), **loader_options)
  compiled = torch.compile(model, dynamic=True)
  with SummaryWriter(comment="_pretrain", flush_secs=15) as writer:
    print(f"TensorBoard logs: {writer.log_dir}")
    settings = dict(dataset=data, tokenizer=data.with_suffix(".pkl"), chunks=len(dataset),
                    vocab_size=tok.vocab_size, merges=len(tok.vocab), horizon=HORIZON,
                    batch_size=args.batch_size, num_workers=args.num_workers, cache=not args.no_cache,
                    epochs=args.epochs, learning_rate=optimizer.param_groups[0]["lr"], device=device,
                    parameters=sum(p.numel() for p in model.parameters()))
    if args.resume is not None:
      settings.update(resume=args.resume, completed_epoch=completed_epoch, step=step)
    settings.update({k: v for k, v in vars(Config).items() if k.isupper()})
    writer.add_text("run/settings", "\n".join(f"- {k} = {v}" for k, v in settings.items()))
    interrupt_requested = False

    def request_interrupt(signum, frame):
      nonlocal interrupt_requested
      interrupt_requested = True

    # Let an in-flight optimizer update and its step counter finish together.
    previous_handler = signal.signal(signal.SIGINT, request_interrupt)
    try:
      for epoch in range(completed_epoch + 1, args.epochs + 1):
        started = time.perf_counter()
        total_loss = torch.zeros((), device=device)
        counts = torch.zeros(4, dtype=torch.long, device=device)
        bar = tqdm(loader, desc=f"Epoch {epoch}")
        for image, tokens in bar:
          if interrupt_requested:
            raise KeyboardInterrupt
          image = image.to(device, non_blocking=pin_memory)
          tokens = tokens.to(device, non_blocking=pin_memory)
          logits = compiled(tokens[:, :-1], compiled.encoder_img(image))
          loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten(), ignore_index=tok.pad_id)
          optimizer.zero_grad(set_to_none=True)
          loss.backward()
          optimizer.step()
          step += 1
          with torch.no_grad():
            valid = tokens != tok.pad_id
            hits = logits.argmax(dim=-1) == tokens
            token_count = valid.sum()
            counts += torch.stack((token_count, (hits & valid).sum(), hits[:, 0].sum(),
                                   (hits | ~valid).all(dim=1).sum()))
            total_loss += loss.detach() * token_count
          if step == 1 or step % LOG_EVERY == 0:
            modules = list(model.named_children())
            batch_loss, norm_value, *module_norms = torch.stack(
                [loss.detach(), grad_norm(model), *(grad_norm(module) for _, module in modules)]).tolist()
            writer.add_scalar("loss/step", batch_loss, step)
            writer.add_scalar("gradients/global_norm", norm_value, step)
            for (name, _), norm in zip(modules, module_norms):
              writer.add_scalar(f"gradients/{name}_norm", norm, step)
            bar.set_postfix(loss=f"{batch_loss:.4f}", grad=f"{norm_value:.3f}")
        completed_epoch = epoch
        epoch_loss = (total_loss / counts[0]).item()
        total_tokens, token_hits, first_hits, exact = counts.tolist()
        writer.add_scalar("loss/epoch", epoch_loss, epoch)
        elapsed = time.perf_counter() - started
        chunks = len(dataset)
        metrics = {
          "accuracy/token": token_hits / total_tokens, "accuracy/first_token": first_hits / chunks,
          "accuracy/exact_chunk": exact / chunks, "speed/chunks_per_second": chunks / elapsed,
        }
        for tag, value in metrics.items():
          writer.add_scalar(tag, value, epoch)
        if epoch % SAVE_EVERY == 0 or epoch == args.epochs:
          save_checkpoint(model, optimizer, epoch, step, loss=epoch_loss)
          last_saved_step = step
          writer.add_scalar("checkpoint/epoch", epoch, step)
        writer.flush()
        if interrupt_requested:
          raise KeyboardInterrupt
    except KeyboardInterrupt:
      print("\nInterrupted")
      if step != last_saved_step:
        save_checkpoint(model, optimizer, epoch, step, interrupted=True, completed_epoch=completed_epoch)
        writer.add_scalar("checkpoint/epoch", completed_epoch, step)
        writer.add_text("checkpoint/status", "Interrupted and saved vla.pt", step)
    finally:
      signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__": main()
