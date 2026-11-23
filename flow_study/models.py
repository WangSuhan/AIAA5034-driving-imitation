"""Matched-capacity Gaussian BC, GMM BC and conditional flow-matching BC."""
from pathlib import Path
import time
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import BasePolicy
from imitation.algorithms.bc import BC
from imitation.util import logger


class SupervisedPairs(torch.utils.data.Dataset):
    def __init__(self, observations, actions):
        self.obs = torch.as_tensor(observations.copy())
        self.acts = torch.as_tensor(actions.copy())

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, index):
        return dict(obs=self.obs[index], acts=self.acts[index])


def supervised_loader(observations, actions):
    # Action chunks have no meaningful one-step next_obs. Use imitation's
    # documented iterable-of-batches interface rather than fabricated transitions.
    return torch.utils.data.DataLoader(SupervisedPairs(observations, actions),
                                      batch_size=128, shuffle=True, drop_last=True)


class ActionPolicy(BasePolicy):
    def __init__(self, obs_dim, chunk=1, kind="gaussian", width=128, scale=.2, nfe=16):
        super().__init__(gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32),
                         gym.spaces.Box(-1., 1., (chunk,), np.float32))
        self.config = dict(obs_dim=obs_dim, chunk=chunk, kind=kind, width=width, scale=scale, nfe=nfe)
        self.kind, self.chunk, self.scale, self.nfe = kind, chunk, scale, nfe
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        inputs = obs_dim + (chunk + 9 if kind == "flow" else 0)
        outputs = chunk if kind != "gmm" else 2 + 4 * chunk
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))

    def set_normalization(self, observations):
        self.obs_mean.copy_(torch.as_tensor(observations.mean(0), device=self.device))
        self.obs_std.copy_(torch.as_tensor(np.maximum(observations.std(0), .1), device=self.device))

    def normalized(self, obs):
        return (obs.to(self.device) - self.obs_mean) / self.obs_std

    def mixture(self, obs):
        raw = self.net(self.normalized(obs))
        logits = raw[:, :2]
        means = raw[:, 2:2 + 2 * self.chunk].reshape(-1, 2, self.chunk)
        log_std = raw[:, 2 + 2 * self.chunk:].reshape(-1, 2, self.chunk).clamp(-5., .5)
        return logits, means, log_std

    def velocity(self, obs_normalized, noisy, t):
        frequencies = torch.tensor([1., 2., 4., 8.], device=noisy.device)[None]
        phase = 2 * torch.pi * t * frequencies
        embedding = torch.cat([t, phase.sin(), phase.cos()], dim=-1)
        return self.net(torch.cat([obs_normalized, noisy, embedding], dim=-1))

    def evaluate_actions(self, obs, acts):
        acts = acts.to(self.device) / self.scale
        if self.kind == "gaussian":
            mean = self.net(self.normalized(obs))
            log_prob = -0.5 * (((acts - mean) / .15) ** 2).sum(-1)
        elif self.kind == "gmm":
            logits, mean, log_std = self.mixture(obs)
            z = (acts[:, None] - mean) / log_std.exp()
            log_component = (-.5 * z.square() - log_std - .5 * np.log(2 * np.pi)).sum(-1)
            log_prob = torch.logsumexp(logits.log_softmax(-1) + log_component, dim=1)
        else:
            raise TypeError("Flow uses conditional flow-matching loss, not an action likelihood surrogate")
        return torch.zeros_like(log_prob), log_prob, torch.zeros_like(log_prob)

    @torch.no_grad()
    def sample_chunks(self, observations, noise=None, uniform=None, deterministic=False):
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if obs.ndim == 1:
            obs = obs[None]
        n = len(obs)
        noise = torch.randn(n, self.chunk, device=self.device) if noise is None else torch.as_tensor(noise, dtype=torch.float32, device=self.device).reshape(n, self.chunk)
        if self.kind == "gaussian":
            output = self.net(self.normalized(obs))
            if not deterministic:
                output = output + .15 * noise
        elif self.kind == "gmm":
            logits, mean, log_std = self.mixture(obs)
            if deterministic:
                component = logits.argmax(-1)
            else:
                u = torch.rand(n, device=self.device) if uniform is None else torch.as_tensor(uniform, device=self.device).reshape(n)
                component = (u > logits.softmax(-1)[:, 0]).long()
            output = mean[torch.arange(n), component]
            if not deterministic:
                output = output + log_std[torch.arange(n), component].exp() * noise
        else:
            output = noise
            c = self.normalized(obs)
            for step in range(self.nfe):
                t = torch.full((n, 1), step / self.nfe, device=self.device)
                output = output + self.velocity(c, output, t) / self.nfe
        return (output * self.scale).clamp(-1, 1)

    def _predict(self, observation, deterministic=False):
        return self.sample_chunks(observation, deterministic=deterministic)

    def save_checkpoint(self, path, metadata):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=self.config, state_dict=self.state_dict(), metadata=metadata), path)

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        data = torch.load(path, map_location=device)
        policy = cls(**data["config"]).to(device)
        policy.load_state_dict(data["state_dict"])
        policy.eval()
        return policy, data["metadata"]


def fit_policy(kind, observations, actions, seed, steps, folder, width=128, nfe=16, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ActionPolicy(observations.shape[1], actions.shape[1], kind, width=width, nfe=nfe).to(device)
    policy.set_normalization(observations)
    started = time.monotonic()
    log = logger.configure(str(Path(folder) / "training"), ["csv"])
    losses = []
    if kind != "flow":
        trainer = BC(observation_space=policy.observation_space, action_space=policy.action_space,
                     policy=policy, demonstrations=supervised_loader(observations, actions),
                     rng=np.random.default_rng(seed), batch_size=128, ent_weight=0.,
                     optimizer_kwargs=dict(lr=3e-4), device=device, custom_logger=log)
        trainer.train(n_batches=steps, progress_bar=False)
    else:
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        obs = torch.as_tensor(observations, device=device)
        targets = torch.as_tensor(actions, device=device) / policy.scale
        for step in range(steps):
            indices = torch.randint(len(obs), (128,), device=device)
            target, condition = targets[indices], policy.normalized(obs[indices])
            noise = torch.randn_like(target)
            t = torch.rand(128, 1, device=device)
            noisy = (1 - t) * noise + t * target
            velocity = policy.velocity(condition, noisy, t)
            loss = (velocity - (target - noise)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.)
            optimizer.step()
            if step % 100 == 0 or step == steps - 1:
                losses.append(dict(update=step + 1, cfm_loss=float(loss.detach().cpu())))
        import pandas as pd
        pd.DataFrame(losses).to_csv(Path(folder) / "flow_loss.csv", index=False)
    metadata = dict(kind=kind, seed=seed, updates=steps, samples=len(observations),
                    chunk=actions.shape[1], parameters=sum(p.numel() for p in policy.parameters()),
                    training_seconds=time.monotonic() - started, device=device,
                    library="imitation.BC" if kind != "flow" else "PyTorch conditional flow matching")
    policy.save_checkpoint(Path(folder) / "policy.pt", metadata)
    policy.to("cpu")
    policy.eval()
    return policy, metadata


class ChunkController:
    def __init__(self, policy, seed, execute=None, fresh=False):
        self.policy = policy
        self.rng = np.random.default_rng(seed)
        self.execute = execute or (1 if policy.chunk == 1 else 2)
        self.fresh = fresh
        self.noise = self.rng.normal(size=(1, policy.chunk)).astype(np.float32)
        self.uniform = self.rng.uniform(size=1).astype(np.float32)
        self.queue = []
        self.latencies = []

    def action(self, observation):
        if not self.queue:
            if self.fresh:
                self.noise = self.rng.normal(size=(1, self.policy.chunk)).astype(np.float32)
                self.uniform = self.rng.uniform(size=1).astype(np.float32)
            started = time.perf_counter()
            plan = self.policy.sample_chunks(observation, self.noise, self.uniform,
                                             deterministic=self.policy.kind == "gaussian").cpu().numpy()[0]
            self.latencies.append((time.perf_counter() - started) * 1000)
            self.queue = plan[:self.execute].tolist()
        return np.array([self.queue.pop(0)], np.float32)
