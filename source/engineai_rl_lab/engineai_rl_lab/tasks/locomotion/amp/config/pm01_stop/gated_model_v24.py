"""Same deterministic controller; adequate, smooth low-speed learning variance."""
import torch
from torch.distributions import Normal
from .gated_model_v22 import PM01FullLowActor
from .gated_model_v14 import balance_gate

class PM01CaptureExplorationActor(PM01FullLowActor):
    def action_std(self,raw):
        if self._reference_mode:return torch.full_like(raw[:,:1],.001).expand(-1,23)
        speed=((2.05-raw[:,1125:1126].clamp_min(0.))/.25).clamp(0.,1.)
        # Exactly the old .001 at qualified running commands. At low speed,
        # .005 action units correspond to only .001-.0025 rad joint targets.
        floor=.001+.004*speed
        return torch.maximum(self.distribution.std_param[None,:]*balance_gate(raw),floor)

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        mean=super().forward(obs,masks,hidden_state,stochastic_output=False)
        if self.distribution is not None and stochastic_output:
            raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
            self.distribution.update(mean)
            self.distribution._distribution=Normal(mean,self.action_std(raw))
            return self.distribution.sample()
        return mean
