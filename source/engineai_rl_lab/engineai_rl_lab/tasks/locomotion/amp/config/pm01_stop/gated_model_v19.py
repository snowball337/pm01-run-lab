"""Freeze the physical capture controller; learn bounded moving-only corrections."""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Normal
from .gated_model_v14 import PM01BalanceActor,balance_gate


def correction_gate(raw):
    speed=raw[:,1125].clamp_min(0.)
    pose=raw[:,322:345].square().mean(1).sqrt()
    qvel=raw[:,667:690].square().mean(1).sqrt()
    tilt=raw[:,1122:1124].norm(dim=1)
    recover=torch.maximum(((pose-.06)/.12).clamp(0.,1.),torch.maximum(((qvel-.15)/.45).clamp(0.,1.),((tilt-.04)/.1).clamp(0.,1.)))
    return (((2.05-speed)/.25).clamp(0.,1.)*torch.maximum((speed/.15).clamp(0.,1.),recover)).unsqueeze(1)


class PM01DirectCorrectionActor(PM01BalanceActor):
    def __init__(self,*args,**kwargs):
        # Same precision in PPO and read-only inference; no global environment edits.
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        super().__init__(*args,**kwargs)
        for p in self.parameters():p.requires_grad_(False)
        self.correction_mlp=nn.Sequential(nn.Linear(1129,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,13))
        nn.init.zeros_(self.correction_mlp[-1].weight)
        nn.init.zeros_(self.correction_mlp[-1].bias)
        bounds=torch.zeros(23)
        bounds[:13]=torch.full((13,),.1)
        self.register_buffer('correction_bounds',bounds)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if 'correction_mlp.0.weight' not in state_dict:
            current=self.state_dict()
            extra={k for k in current if k.startswith('correction_mlp.') or k=='correction_bounds'}
            full=set(current)-extra
            legacy={k for k in full if not k.startswith('skill_mlp.') and k!='_reference_only'}
            if set(state_dict) not in (full,legacy):raise ValueError('Unexpected correction parent/teacher state keys')
            current.update(state_dict)
            if set(state_dict)==legacy:current['_reference_only']=torch.tensor(True)
            state_dict=current
        result=nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)
        self._reference_mode=bool(self._reference_only.item())
        return result

    def action_std(self,raw):
        return (correction_gate(raw)*self.correction_bounds[None,:]*.1).clamp_min(.001)

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self._reference_mode:mean=base
        else:
            hidden=latent
            for layer in list(self.skill_mlp)[:-1]:hidden=layer(hidden)
            skill=list(self.skill_mlp)[-1](hidden)
            gate=balance_gate(raw)
            core=torch.where(gate<=0.,base,torch.where(gate>=1.,skill,base+gate*(skill-base)))
            correction=torch.nn.functional.pad(torch.tanh(self.correction_mlp(latent)),(0,10))*self.correction_bounds
            mean=core+correction_gate(raw)*correction
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean)
            self.distribution._distribution=Normal(mean,self.action_std(raw))
            return self.distribution.sample()
        return mean

    def as_onnx(self,verbose=False):return _ExportDirectCorrection(self,verbose)
    def as_jit(self):return _ExportDirectCorrection(self,False)


class _ExportDirectCorrection(nn.Module):
    is_recurrent=False
    def __init__(self,actor,verbose=False):
        super().__init__();self.obs_normalizer=deepcopy(actor.obs_normalizer)
        self.mlp=deepcopy(actor.mlp);self.skill_hidden=deepcopy(nn.Sequential(*list(actor.skill_mlp)[:-1]))
        self.skill_output=deepcopy(list(actor.skill_mlp)[-1]);self.correction_mlp=deepcopy(actor.correction_mlp)
        self.register_buffer('correction_bounds',actor.correction_bounds.clone())
        self.reference_mode=actor._reference_mode;self.input_size=1129;self.verbose=verbose
    def forward(self,raw):
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self.reference_mode:return base
        hidden=self.skill_hidden(latent);skill=self.skill_output(hidden);gate=balance_gate(raw)
        core=torch.where(gate<=0.,base,torch.where(gate>=1.,skill,base+gate*(skill-base)))
        correction=torch.nn.functional.pad(torch.tanh(self.correction_mlp(latent)),(0,10))*self.correction_bounds
        return core+correction_gate(raw)*correction
    def get_dummy_inputs(self):return (torch.zeros(1,1129),)
    @property
    def input_names(self):return ['obs']
    @property
    def output_names(self):return ['actions']
    @torch.jit.export
    def reset(self):pass
