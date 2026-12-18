import argparse
import json
import random
from pathlib import Path

import torch

from model import load_actor
from ppo import Policy, PushCubeChunks
from tokenizer import demo_file


def main():
  parser = argparse.ArgumentParser(description="Evaluate a PushCube policy headlessly.")
  parser.add_argument("--checkpoint", type=Path, default=Path("vla.pt"))
  parser.add_argument("--tokenizer", type=Path)
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--seed", type=int, help="Seed for environment selection and policy sampling.")
  args = parser.parse_args()
  if args.episodes < 1:
    parser.error("--episodes must be positive")

  with demo_file().with_suffix(".json").open() as file:
    first_seed = 1 + max(ep["episode_seed"] for ep in json.load(file)["episodes"])
  seeds = random.Random(args.seed).sample(range(first_seed, 2**32), args.episodes)
  if args.seed is not None:
    torch.manual_seed(args.seed)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  policy = Policy(load_actor(args.checkpoint, args.tokenizer)).to(device).eval()

  env = PushCubeChunks(1)
  successes = 0
  try:
    for episode, seed in enumerate(seeds, start=1):
      image, _ = env.reset(seed=seed)
      while True:
        _, _, commands = policy.sample_action(image.to(device))
        image, _, terminated, truncated, info = env.step(commands)
        if (terminated | truncated).item():
          break
      success = info["success"].item()
      successes += success
      print(f"Episode {episode}/{args.episodes} (seed {seed}): {'success' if success else 'failure'}", flush=True)
  finally:
    env.close()
  print(f"Success rate: {successes}/{args.episodes} ({successes / args.episodes:.1%})")


if __name__ == "__main__": main()
