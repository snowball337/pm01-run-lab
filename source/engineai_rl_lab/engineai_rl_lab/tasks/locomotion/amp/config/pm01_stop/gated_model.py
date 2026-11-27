"""One exportable actor: immutable qualified backbone plus a trainable skill head.

The gate is exactly zero for the accepted running command range and for the
qualified quiet-standing basin. Only observable policy features enter the gate.
"""
from copy import deepcopy
import torch
from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP


def skill_gate(raw):
    vx=raw[:,1125].clamp_min(0.)
    low_speed=((2.05-vx)/.25).clamp(0.,1.)
    command=(vx/.15).clamp(0.,1.)
    pose=raw[:,322:345].square().mean(1).sqrt()
    recovering=((pose-.08)/.12).clamp(0.,1.)
    tilt=((raw[:,1122:1124].square().sum(1).sqrt()-.16)/.14).clamp(0.,1.)
    return (low_speed*torch.maximum(command,torch.maximum(recovering,tilt))).unsqueeze(1)


class PM01GatedActor(MLPModel):
    def __init__(self,*args,skill_hidden_dims=(1024,512,256),**kwargs):
        super().__init__(*args,**kwargs)
        if self.obs_dim!=1129:raise ValueError('Gated PM01 actor requires the audited1129-feature policy layout')
        self.skill_mlp=MLP(self.obs_dim,23,list(skill_hidden_dims),'elu')
        self.register_buffer('_reference_only',torch.tensor(False))
        self._reference_mode=False
        for p in self.mlp.parameters():p.requires_grad_(False)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if 'skill_mlp.0.weight' not in state_dict:
            current=self.state_dict()
            base={key for key in current if not key.startswith('skill_mlp.') and key!='_reference_only'}
            if set(state_dict)!=base:raise ValueError('Legacy teacher must supply its complete base actor state')
            current.update(state_dict);current['_reference_only']=torch.tensor(True)
            state_dict=current
        result=super().load_state_dict(state_dict,strict=strict,assign=assign)
        self._reference_mode=bool(self._reference_only.item())
        return result

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self._reference_mode:mean=base
        else:
            skill=self.skill_mlp(latent);gate=skill_gate(raw)
            mixed=base+gate*(skill-base)
            mean=torch.where(gate<=0.,base,torch.where(gate>=1.,skill,mixed))
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean);return self.distribution.sample()
        return mean

    def as_onnx(self,verbose=False):return _ExportGatedActor(self,verbose)
    def as_jit(self):return _ExportGatedActor(self,False)


class _ExportGatedActor(nn.Module):
    is_recurrent=False
    def __init__(self,model,verbose=False):
        super().__init__();self.obs_normalizer=deepcopy(model.obs_normalizer)
        self.mlp=deepcopy(model.mlp);self.skill_mlp=deepcopy(model.skill_mlp)
        self.reference_mode=model._reference_mode;self.input_size=1129;self.verbose=verbose
    def forward(self,raw):
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self.reference_mode:return base
        skill=self.skill_mlp(latent);gate=skill_gate(raw)
        mixed=base+gate*(skill-base)
        return torch.where(gate<=0.,base,torch.where(gate>=1.,skill,mixed))
    def get_dummy_inputs(self):return (torch.zeros(1,self.input_size),)
    @property
    def input_names(self):return ['obs']
    @property
    def output_names(self):return ['actions']
    @torch.jit.export
    def reset(self):pass
