"""Exploration follows the trainable skill gate; the deterministic graph is unchanged."""
import torch
from torch.distributions import Normal
from .gated_model import PM01GatedActor,skill_gate
class PM01SkillExplorationActor(PM01GatedActor):
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        mean=super().forward(obs,masks,hidden_state,stochastic_output=False)
        if self.distribution is None or not stochastic_output:return mean
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        gate=torch.zeros_like(raw[:,:1]) if self._reference_mode else skill_gate(raw)
        self.distribution.update(mean)
        std=(self.distribution.std*gate).clamp_min(.001)
        self.distribution._distribution=Normal(mean,std)
        return self.distribution.sample()
