# PPO rollout, GAE, and update loops adapted from the local CleanRL reference.
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mani_skill.envs
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from gymnasium.vector.utils import batch_space
from scipy.fft import idct
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from model import load_actor
from tokenizer import ACTION_DIM, FACTOR, HORIZON


CHUNK_SIZE = HORIZON * ACTION_DIM


@dataclass
class Args:
    checkpoint: Path = Path("vla.pt")
    """Pretrained VLA checkpoint."""
    tokenizer: Path | None = None
    """Matching FAST tokenizer. Defaults to the pickle beside the largest demonstration HDF5 file."""
    output: Path = Path("ppo.pt")
    """Fine-tuned checkpoint."""
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    warmup_steps: int = 5_000
    """Number of action chunks across environments to collect before PPO updates begin."""
    num_iterations: int = 200
    """Number of PPO rollouts after critic warmup."""
    actor_update_interval: int = 2
    """Number of post-warmup critic optimizer steps per actor optimizer step."""
    num_envs: int = 8
    """Number of PushCube environments collecting chunks in parallel."""
    num_steps: int = 64
    """Number of action chunks collected per environment per rollout."""
    learning_rate: float = 3e-5
    critic_learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    """Discount per action chunk."""
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def camera_rgb(obs):
    return obs["sensor_data"]["base_camera"]["rgb"]


class PushCubeChunks:
    def __init__(self, num_envs, render=False):
        self.render = render
        self.env = gym.make("PushCube-v1", obs_mode="rgb", control_mode="pd_joint_pos",
                            num_envs=num_envs, max_episode_steps=100, reward_mode="sparse",
                            render_mode="human" if render else None)
        self.num_envs = num_envs
        self.device = self.env.unwrapped.device
        space = self.env.unwrapped.single_action_space
        self.action_low = torch.as_tensor(space.low, device=self.device)
        self.action_high = torch.as_tensor(space.high, device=self.device)

    def reset(self, *, seed=None, options=None):
        if options:
            mask = torch.as_tensor(options["reset_mask"], device=self.device)
            options = {"env_idx": mask.nonzero().flatten()}
        obs, _ = self.env.reset(seed=seed, options=options)
        return camera_rgb(obs), {}

    def step(self, commands):
        # FAST samples can reconstruct joint targets outside the controller bounds.
        commands = torch.as_tensor(commands, device=self.device).clamp(self.action_low, self.action_high)
        chunk_reward = torch.zeros(self.num_envs, device=self.device)
        length = torch.zeros_like(chunk_reward, dtype=torch.long)
        terminated = torch.zeros_like(length, dtype=torch.bool)
        truncated = torch.zeros_like(terminated)
        success = torch.zeros_like(terminated)
        image = None
        for command in commands.unbind(dim=1):
            active = ~(terminated | truncated)
            if self.render:
                start = time.perf_counter()
            obs, reward, term, trunc, info = self.env.step(command)
            if self.render:
                self.env.render()
                time.sleep(max(0.0, 0.05 - (time.perf_counter() - start)))
            rgb = camera_rgb(obs)
            # Camera tensors can live on a different device from the simulator state.
            if image is None:
                image = rgb.clone()
            else:
                image = torch.where(active.to(rgb.device)[:, None, None, None], rgb, image)
            chunk_reward += torch.where(active, reward, 0.0)
            length += active
            success |= active & info["success"]
            terminated |= active & term
            truncated |= active & trunc
            if (terminated | truncated).all():
                break
        return image, chunk_reward, terminated, truncated, {"length": length, "success": success}

    def close(self):
        self.env.close()


class CPUChunkEnv(gym.Env):
    """Expose one CPU simulator to a Gymnasium vector worker."""

    def __init__(self):
        self.sim = PushCubeChunks(1)
        self.observation_space = camera_rgb(self.sim.env.unwrapped.single_observation_space)
        self.action_space = batch_space(self.sim.env.unwrapped.single_action_space, HORIZON)

    def reset(self, *, seed=None, options=None):
        image, info = self.sim.reset(seed=seed, options=options)
        return image[0].cpu().numpy(), info

    def step(self, commands):
        image, reward, terminated, truncated, info = self.sim.step(commands[None])
        return image[0].cpu().numpy(), reward.item(), terminated.item(), truncated.item(), {
            "length": info["length"].item(),
            "success": info["success"].item(),
        }

    def close(self):
        self.sim.close()


def make_env(num_envs, device):
    if device.type == "cuda" and num_envs > 1:
        return PushCubeChunks(num_envs)
    env_fns = [CPUChunkEnv] * num_envs
    autoreset = gym.vector.AutoresetMode.DISABLED
    if num_envs == 1:
        return gym.vector.SyncVectorEnv(env_fns, autoreset_mode=autoreset)
    return gym.vector.AsyncVectorEnv(env_fns, context="spawn", autoreset_mode=autoreset)


class Policy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        tok = actor.tok
        self.token_values = [tok.decode([token]) for token in range(tok.eos_id)]
        # EOS cannot fill a chunk. Padding is valid only after the chunk is full.
        self.register_buffer(
            "token_widths",
            torch.tensor([len(values) for values in self.token_values] + [CHUNK_SIZE + 1, 0]),
        )
        if CHUNK_SIZE > actor.config.T:
            raise ValueError("The VLA context must fit a full uncompressed action chunk")

    def action_distribution(self, logits, remaining):
        remaining = torch.as_tensor(remaining, device=logits.device).unsqueeze(-1)
        valid = (self.token_widths <= remaining) & ((self.token_widths > 0) == (remaining > 0))
        return Categorical(logits=(logits / self.actor.config.TEMP).masked_fill(~valid, -torch.inf))

    @torch.no_grad()
    def sample_action(self, image):
        """Sample and decode one FAST action chunk per image."""
        tok = self.actor.tok
        img_enc = self.actor.encoder_img(image)
        batch_size = image.shape[0]
        action = torch.full((batch_size, CHUNK_SIZE), tok.pad_id, dtype=torch.long, device=image.device)
        remaining = torch.full_like(action[:, 0], CHUNK_SIZE)
        logprob = img_enc.new_zeros(batch_size)
        for index in range(CHUNK_SIZE):
            logits = self.actor(action[:, :index], img_enc)[:, -1]
            probs = self.action_distribution(logits, remaining)
            token = probs.sample()
            logprob += probs.log_prob(token)
            action[:, index] = token
            remaining -= self.token_widths[token]
            if not remaining.any():
                break
        decoded = [
            [value for token in sequence if token != tok.pad_id for value in self.token_values[token]]
            for sequence in action.tolist()
        ]
        coeffs = (np.asarray(decoded).reshape(batch_size, HORIZON, ACTION_DIM) + tok.min) * FACTOR
        commands = idct(coeffs, axis=1, norm="ortho").astype(np.float32)
        return action, logprob, commands


class Agent(Policy):
    def __init__(self, actor):
        super().__init__(actor)
        self.critic = deepcopy(actor)
        self.critic.head[-1] = layer_init(nn.Linear(actor.config.D, 1), std=1.0)

    def get_value(self, image):
        features = self.critic.blocks(self.critic.encoder_img(image))
        return self.critic.head(features).flatten()

    def evaluate_action(self, image, action):
        """Score the stored sequence with the same masks used during sampling."""
        widths = self.token_widths[action]
        remaining = CHUNK_SIZE - (widths.cumsum(dim=-1) - widths)
        logits = self.actor(action[:, :-1], self.actor.encoder_img(image))
        probs = self.action_distribution(logits, remaining)
        return probs.log_prob(action).sum(dim=-1), probs.entropy().sum(dim=-1)


def train(args, env, agent, optimizer, writer):
    device = agent.token_widths.device
    global_step = 0
    start_time = time.time()
    next_image, _ = env.reset(seed=args.seed)
    next_image = torch.as_tensor(next_image, device=device)
    episode_return = torch.zeros(args.num_envs, device=device)
    episode_length = torch.zeros(args.num_envs, device=device, dtype=torch.long)

    rollout_shape = (args.num_steps, args.num_envs)
    rollout_obs = next_image.new_empty((args.num_steps,) + next_image.shape)
    rollout_actions = torch.empty((*rollout_shape, CHUNK_SIZE), dtype=torch.long, device=device)
    rollout_logprobs = torch.empty(rollout_shape, device=device)
    rollout_rewards = torch.empty_like(rollout_logprobs)
    rollout_dones = torch.empty_like(rollout_logprobs)
    rollout_values = torch.empty_like(rollout_logprobs)

    # A vector step collects one chunk per environment.
    warmup_vector_steps = (args.warmup_steps + args.num_envs - 1) // args.num_envs
    warmup_iterations = (warmup_vector_steps + args.num_steps - 1) // args.num_steps
    ppo_critic_steps = 0
    for iteration in range(1, warmup_iterations + args.num_iterations + 1):
        ppo_iteration = iteration - warmup_iterations
        warmup = ppo_iteration <= 0
        stop_actor_for_kl = False
        if args.anneal_lr and not warmup:
            frac = 1.0 - (ppo_iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate
            optimizer.param_groups[1]["lr"] = frac * args.critic_learning_rate

        num_steps = args.num_steps
        if warmup:
            num_steps = min(num_steps, warmup_vector_steps - (iteration - 1) * args.num_steps)
        batch_size = num_steps * args.num_envs
        obs = rollout_obs[:num_steps]
        actions = rollout_actions[:num_steps]
        logprobs = rollout_logprobs[:num_steps]
        rewards = rollout_rewards[:num_steps]
        dones = rollout_dones[:num_steps]
        values = rollout_values[:num_steps]

        successes = []
        for step in range(num_steps):
            global_step += args.num_envs
            obs[step] = next_image

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, commands = agent.sample_action(next_image)
                values[step] = agent.get_value(next_image)
            actions[step] = action
            logprobs[step] = logprob

            next_image, chunk_reward, terminated, truncated, info = env.step(commands)
            next_image = torch.as_tensor(next_image, device=device)
            chunk_reward = torch.as_tensor(chunk_reward, dtype=rewards.dtype, device=device)
            terminated = torch.as_tensor(terminated, device=device)
            truncated = torch.as_tensor(truncated, device=device)
            episode_return += chunk_reward
            episode_length += torch.as_tensor(info["length"], device=device)
            done = terminated | truncated
            dones[step] = done
            rewards[step] = chunk_reward
            if done.any():
                success = torch.as_tensor(info["success"], device=device)
                for ep_return, ep_length, ep_success in zip(
                    episode_return[done].tolist(), episode_length[done].tolist(), success[done].tolist()
                ):
                    successes.append(ep_success)
                    writer.add_scalar("charts/episodic_return", ep_return, global_step)
                    writer.add_scalar("charts/episodic_length", ep_length, global_step)
                    writer.add_scalar("charts/episodic_success", int(ep_success), global_step)
                next_image, _ = env.reset(options={"reset_mask": done.cpu().numpy()})
                next_image = torch.as_tensor(next_image, device=device)
                episode_return[done] = 0
                episode_length[done] = 0

        # GAE treats the task deadline as terminal and bootstraps only ongoing episodes.
        with torch.no_grad():
            next_value = agent.get_value(next_image)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                nextnonterminal = 1.0 - dones[t]
                nextvalues = next_value if t == num_steps - 1 else values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # Flatten time and environment dimensions only after GAE.
        b_obs = obs.flatten(0, 1)
        b_actions = actions.flatten(0, 1)
        b_logprobs = logprobs.flatten()
        b_advantages = advantages.flatten()
        b_returns = returns.flatten()
        b_values = values.flatten()

        # Optimizing the policy and value network
        b_inds = np.arange(batch_size)
        policy_stats = []
        value_losses = []
        grad_norms = []
        num_minibatches = min(args.num_minibatches, batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for indices in np.array_split(b_inds, num_minibatches):
                mb_inds = torch.as_tensor(indices, device=device)
                newvalue = agent.get_value(b_obs[mb_inds])

                # Value loss
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                if args.clip_vloss and not warmup:
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * v_loss_unclipped.mean()

                loss = v_loss if warmup else v_loss * args.vf_coef
                if not warmup:
                    ppo_critic_steps += 1
                update_actor = (
                    not warmup
                    and not stop_actor_for_kl
                    and ppo_critic_steps % args.actor_update_interval == 0
                )
                if update_actor:
                    newlogprob, entropy = agent.evaluate_action(b_obs[mb_inds], b_actions[mb_inds])
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

                    if args.target_kl is not None and approx_kl > args.target_kl:
                        stop_actor_for_kl = True
                    else:
                        mb_advantages = b_advantages[mb_inds]
                        if args.norm_adv and mb_advantages.numel() > 1:
                            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                        entropy_loss = entropy.mean()
                        loss = loss + pg_loss - args.ent_coef * entropy_loss
                        policy_stats.append(torch.stack((pg_loss.detach(), entropy_loss.detach(), approx_kl, clipfrac)))

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norms.append(nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm))
                optimizer.step()
                value_losses.append(v_loss.detach())

        y_pred, y_true = values.cpu().numpy(), returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        if successes:
            writer.add_scalar("charts/success_rate", np.mean(successes), global_step)
        if grad_norms:
            norms = torch.stack(grad_norms)
            writer.add_scalar("optimizer/grad_norm_before_clip", norms.mean().item(), global_step)
            writer.add_scalar("optimizer/grad_norm_max", norms.max().item(), global_step)
            writer.add_scalar("optimizer/grad_clip_fraction", (norms > args.max_grad_norm).float().mean().item(), global_step)
            writer.add_scalar("losses/value_loss", torch.stack(value_losses).mean().item(), global_step)
        if args.anneal_lr and not warmup:
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/critic_learning_rate", optimizer.param_groups[1]["lr"], global_step)
        writer.add_scalar("rollout/episodes", len(successes), global_step)
        writer.add_scalar("rollout/mean_value", values.mean().item(), global_step)
        writer.add_scalar("rollout/mean_return_target", returns.mean().item(), global_step)
        writer.add_scalar("rollout/advantage_std", advantages.std(unbiased=False).item(), global_step)
        writer.add_scalar("rollout/tokens_per_chunk", (actions != agent.actor.tok.pad_id).sum().item() / batch_size, global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        if policy_stats:
            means = torch.stack(policy_stats).mean(dim=0).tolist()
            for name, value in zip(("policy_loss", "entropy", "approx_kl", "clipfrac"), means):
                writer.add_scalar(f"losses/{name}", value, global_step)
        writer.add_scalar("charts/chunks_per_second", global_step / (time.time() - start_time), global_step)
        writer.add_scalar("charts/actor_updated", int(bool(policy_stats)), global_step)
        phase = "critic warmup" if warmup else "PPO" if policy_stats else "critic only"
        print(f"{phase} rollout {iteration}, chunks={global_step}, value_loss={v_loss.item():.4f}", flush=True)


def main(args):
    if args.warmup_steps < 0 or args.num_iterations < 0 or args.warmup_steps + args.num_iterations == 0:
        raise ValueError("Specify nonnegative warmup steps and PPO iterations with at least one rollout")
    if args.actor_update_interval < 1:
        raise ValueError("Actor update interval must be positive")
    if args.num_envs < 1 or args.num_steps < 1 or args.update_epochs < 1:
        raise ValueError("Environment count, rollout length, and update epochs must be positive")
    if not 1 <= args.num_minibatches <= args.num_envs * args.num_steps:
        raise ValueError("Require 1 <= num_minibatches <= num_envs * num_steps")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    actor = load_actor(args.checkpoint, args.tokenizer)
    agent = Agent(actor).to(device)
    optimizer = optim.Adam(
        [
            {"params": agent.actor.parameters(), "lr": args.learning_rate},
            {"params": agent.critic.parameters(), "lr": args.critic_learning_rate},
        ],
        eps=1e-5,
    )

    env = make_env(args.num_envs, device)
    run_name = f"PushCube-v1__ppo__{args.seed}__{time.time_ns()}"
    try:
        with SummaryWriter(f"runs/{run_name}") as writer:
            writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
            )
            train(args, env, agent, optimizer, writer)
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {**agent.actor.checkpoint(), "critic": agent.critic.state_dict(), "optimizer": optimizer.state_dict()},
        args.output,
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
