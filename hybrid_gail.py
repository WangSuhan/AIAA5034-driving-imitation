"""CPU rollout inference with unchanged CUDA PPO/discriminator optimization.

Small MLPs can spend most of their time waiting for a shared GPU per environment
step. Copies used for rollout inference are refreshed before every PPO rollout.
"""
import copy
import torch
from stable_baselines3 import PPO
from imitation.algorithms.adversarial.gail import GAIL


class HybridPPO(PPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_cpu_rollout_policy"]

    def collect_rollouts(self, *args, **kwargs):
        cuda_policy, cuda_device = self.policy, self.device
        if not hasattr(self, "_cpu_rollout_policy"):
            self._cpu_rollout_policy = copy.deepcopy(cuda_policy).to("cpu")
        self._cpu_rollout_policy.load_state_dict({k: v.detach().cpu() for k, v in cuda_policy.state_dict().items()})
        self.policy = self._cpu_rollout_policy
        self.device = torch.device("cpu")
        try:
            return super().collect_rollouts(*args, **kwargs)
        finally:
            self.policy, self.device = cuda_policy, cuda_device


class HybridGAIL(GAIL):
    def train_gen(self, *args, **kwargs):
        # The discriminator's optimizer remains on CUDA. No discriminator update
        # occurs until train_gen returns and the same parameters are back on CUDA.
        self.reward_train.to("cpu")
        try:
            return super().train_gen(*args, **kwargs)
        finally:
            self.reward_train.to(self.gen_algo.device)
