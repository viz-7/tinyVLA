# TinyVLA

A single file implementation of a VLA from scratch, except we dont support text instructions as text
doesnt matter at this scale.

Supports FAST tokenizer, causal self attention, RoPe, etc...

<img src="img.png">

## Pretraining

With the demonstration HDF5 file and its matching tokenizer `.pkl` under `demos/`, run
`uv run python src/pretrain.py` from the repository root. The script saves `vla.pt`
every 10 epochs and at the end of training. It logs batch and epoch loss to TensorBoard under `runs/`.

To view the loss curves, run `uv run tensorboard --logdir runs` from the repository root.

## TODO
* Add action expert and flow matching training.
