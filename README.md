# TinyVLA

A single file implementation of a VLA from scratch, except we dont support text instructions as text
doesnt matter at this scale.

Supports FAST tokenizer, causal self attention, RoPe, etc...

<img src="img.png">

## Pretraining

Place the demonstration HDF5 file under `demos/`. Run `uv run python src/tokenizer.py` to train the FAST tokenizer and write its matching `.pkl` beside the HDF5 file. Then run
`uv run python src/pretrain.py` from the repository root. The script saves `vla.pt`
every 10 epochs and at the end of training. It logs batch and epoch loss to TensorBoard under `runs/`.

To view the loss curves, run `uv run tensorboard --logdir runs` from the repository root.

## PPO fine-tuning

Run `uv run python src/ppo.py --checkpoint vla.pt --num-envs 4` to fine-tune on PushCube. The script
uses the tokenizer beside the demonstration HDF5 by default. Pass `--tokenizer` to
select the matching FAST pickle explicitly.

The critic starts from the pretrained VLA with a new scalar value head. By default,
the first three rollouts train only the critic, then GAE and PPO train the actor and
critic together. Each rollout collects `--num-steps` FAST action chunks per environment
and shuffles them together for training. Parallel simulation uses ManiSkill's CUDA backend
on CUDA or separate simulator processes on CPU. Use `--num-envs 1` for a single simulator.
The script logs to TensorBoard and saves the actor, critic, and optimizer to `ppo.pt`.

## TODO
* Add action expert and flow matching training.
