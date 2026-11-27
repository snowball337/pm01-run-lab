"""Keep old running exact, allow small learned balance corrections at zero command."""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Normal
from .gated_model import PM01GatedActor,skill_gate

def balance_gate(raw):
    vx=raw[:,1125].clamp_min(0.)
    speed=((2.05-vx)/.25).clamp(0.,1.)
    pose=raw[:,322:345].square().mean(1).sqrt()
    activity=torch.maximum((vx/.15).clamp(0.,1.),torch.maximum(((pose-.08)/.12).clamp(0.,1.),((raw[:,1122:1124].norm(dim=1)-.16)/.14).clamp(0.,1.)))
    return (speed*activity.clamp_min(.1)).unsqueeze(1)

class PM01BalanceActor(PM01GatedActor):
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        gate=torch.zeros_like(raw[:,:1]) if self._reference_mode else balance_gate(raw)
        if self._reference_mode:mean=base
        else:
            skill=self.skill_mlp(latent);mixed=base+gate*(skill-base)
            mean=torch.where(gate<=0.,base,torch.where(gate>=1.,skill,mixed))
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean)
            self.distribution._distribution=Normal(mean,(self.distribution.std*gate).clamp_min(.001))
            return self.distribution.sample()
        return mean
    def as_onnx(self,verbose=False):return _ExportBalance(self,verbose)
    def as_jit(self):return _ExportBalance(self,False)

class _ExportBalance(nn.Module):
    is_recurrent=False
    def __init__(self,model,verbose=False):
        super().__init__();self.obs_normalizer=deepcopy(model.obs_normalizer);self.mlp=deepcopy(model.mlp);self.skill_mlp=deepcopy(model.skill_mlp)
        self.reference_mode=model._reference_mode;self.input_size=1129;self.verbose=verbose
    def forward(self,raw):
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self.reference_mode:return base
        skill=self.skill_mlp(latent);gate=balance_gate(raw);mixed=base+gate*(skill-base)
        return torch.where(gate<=0.,base,torch.where(gate>=1.,skill,mixed))
    def get_dummy_inputs(self):return (torch.zeros(1,1129),)
    @property
    def input_names(self):return ['obs']
    @property
    def output_names(self):return ['actions']
    @torch.jit.export
    def reset(self):pass
