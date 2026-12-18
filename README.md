# TinyVLA

A single file implementation of a VLA from scratch, except we dont support text instructions as text
doesnt matter at this scale.

Supports FAST tokenizer, causal self attention, RoPe, etc...

<img src="img.png">

## Pretraining

Place the demonstration HDF5 file under `demos/`. The scripts select the largest HDF5 file so the merged dataset takes precedence over worker shards.

Run `uv run python src/tokenizer.py` to train one FAST vocabulary across all 10-step windows from all eligible episodes in that file. The script prints the episode and window counts, batches the DCT by episode, and counts token pairs across the dataset without merging across window boundaries. It writes the matching `.pkl` beside the HDF5 file. Then run
`uv run python src/pretrain.py` from the repository root. Use `--batch-size` and `--epochs` to override the defaults of 64 and 500. The script saves `vla.pt`
every 50 epochs, at completion, and on Ctrl+C if there are unsaved updates. Each save replaces the previous file in the working directory. It contains model and optimizer states, action metadata, epoch and step.

To resume, run `uv run python src/pretrain.py --resume --epochs 600`. This loads `vla.pt` with the matching tokenizer and trains through epoch 600, counting epochs already completed. Pass `--resume PATH` to load another checkpoint. The run saves to `vla.pt` and starts a new TensorBoard log using the restored epoch and step counters. If the checkpoint was saved mid-epoch, training keeps the updates already made and starts that epoch again with a fresh shuffle.

The first run caches selected RGB frames and FAST tokens in `.pretrain-cache` beside the HDF5 file. Later runs reuse the memory-mapped cache when the dataset and tokenizer match. Cached batches group similar token lengths to reduce padding. The loader defaults to four persistent workers and uses pinned memory on CUDA. Set `--num-workers` to tune prefetching or to `0` for synchronous loading. Use `--no-cache` to shuffle and read examples directly from HDF5.

TensorBoard logs under `runs/` record settings once, then batch loss and global and per-module gradient norms on step 1 and every 50 steps. Epoch summaries include loss, teacher-forced token, first-token and exact-chunk accuracy, and chunks per second. Checkpoint events mark saves.

To view the loss curves, run `uv run tensorboard --logdir runs` from the repository root.

## PPO fine-tuning

Run `uv run python src/ppo.py --checkpoint vla.pt` to fine-tune on PushCube with eight parallel environments. The script
uses the tokenizer beside the demonstration HDF5 by default. Pass `--tokenizer` to
select the matching FAST pickle explicitly.

The critic starts from the pretrained VLA with a new scalar value head. The first
5,000 FAST action chunks across all environments train only the critic, with no actor
gradients. Set `--warmup-steps` to change the threshold, which rounds up to a whole
parallel environment step. After warmup, the critic updates on every minibatch and the
actor updates once every two critic optimizer steps (`--actor-update-interval 2`).
A full rollout collects `--num-steps` chunks per environment and shuffles them together
for training. Parallel simulation uses ManiSkill's CUDA backend
on CUDA or separate simulator processes on CPU. Use `--num-envs 1` for a single simulator.
PPO gives +1 when the cube reaches the goal and 0 on every other step.
The 100-step deadline ends the episode with no critic bootstrap.
The script logs to TensorBoard and saves the actor, critic, and optimizer to `ppo.pt`.

## Evaluation

Run `uv run python src/test.py` from the repository root to evaluate the latest pretrained `vla.pt` headlessly, or pass `--checkpoint ppo.pt` to evaluate the PPO policy.
Evaluation samples ten distinct seeds above the largest seed in the dataset's JSON file, runs the episodes sequentially, and prints the success rate. Pass `--seed` to repeat the seed selection and policy sampling. PPO and evaluation both allow 100 steps per episode.

Rebuild the tokenizer and retrain after updating from the old chunking code. The final window now overlaps the previous window when needed to include the end of each demonstration. PPO and evaluation reject checkpoints with missing or incompatible tokenizer metadata.

## TODO
* Add action expert and flow matching training.
