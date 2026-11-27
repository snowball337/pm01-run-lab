"""Mild recovery authority from a frozen estimate of existing proprioceptive history."""
from copy import deepcopy
from pathlib import Path
import hashlib,torch
from torch import nn
from torch.distributions import Normal
from .gated_model_v24 import PM01CaptureExplorationActor
from .gated_model_v14 import balance_gate

VELOCITY_KEYS=('_velocity_mean','_velocity_std','_velocity_weight','_velocity_bias','_velocity_gate_enabled')

def estimated_gate(raw,mean,std,weight,bias,cap=.15,ramp=.1):
    velocity=((raw-mean)/std).clamp(-10.,10.)@weight+bias
    speed=velocity.square().sum(1,keepdim=True).sqrt()
    command_gate=((2.05-raw[:,1125:1126].clamp_min(0.))/.25).clamp(0.,1.)
    boost=cap*((speed-.03)/ramp).clamp(0.,1.)*command_gate
    return torch.maximum(balance_gate(raw),boost)

class PM01EstimatedMotionActor(PM01CaptureExplorationActor):
    def __init__(self,*args,velocity_estimator_path,**kwargs):
        super().__init__(*args,**kwargs)
        path=Path(velocity_estimator_path)
        self.velocity_estimator_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        d=torch.load(path,map_location='cpu',weights_only=False)
        if d['input_dim']!=1129:raise ValueError('Velocity estimator changed the actor interface')
        for name,key in [('_velocity_mean','mean'),('_velocity_std','std'),('_velocity_weight','weight'),('_velocity_bias','bias')]:
            self.register_buffer(name,d[key].detach().clone().float())
        self.register_buffer('_velocity_gate_enabled',torch.tensor(False))
        self._velocity_mode=False

    def load_state_dict(self,state_dict,strict=True,assign=False):
        present=[k in state_dict for k in VELOCITY_KEYS]
        if any(present) and not all(present):raise ValueError('Partial velocity-estimator state is not loadable')
        if not any(present):
            # Ancestors construct frozen legacy teachers by copying this actor.
            # Those teachers must retain their ORIGINAL gate and exact function.
            state_dict=dict(state_dict)
            for key in VELOCITY_KEYS:state_dict[key]=getattr(self,key).detach().clone()
            state_dict['_velocity_gate_enabled']=torch.tensor(False)
        else:
            for key in VELOCITY_KEYS[:-1]:
                if not torch.equal(state_dict[key].detach().cpu(),getattr(self,key).detach().cpu()):
                    raise ValueError('Frozen estimator differs from the declared calibrated artifact: '+key)
        result=super().load_state_dict(state_dict,strict=strict,assign=assign)
        self._velocity_mode=bool(self._velocity_gate_enabled.item())
        return result

    def control_gate(self,raw):
        if not self._velocity_mode or self._reference_mode:return balance_gate(raw)
        return estimated_gate(raw,self._velocity_mean,self._velocity_std,self._velocity_weight,self._velocity_bias)

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self._reference_mode:mean=base
        else:
            low=self.skill_mlp(latent);gate=self.control_gate(raw)
            mean=torch.where(gate<=0.,base,torch.where(gate>=1.,low,base+gate*(low-base)))
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean)
            # cap<=.15 only modifies gates below.5, where raw sigma<=.01 is
            # already below the existing.005 floor: actual variance is unchanged.
            self.distribution._distribution=Normal(mean,self.action_std(raw))
            return self.distribution.sample()
        return mean

    def as_onnx(self,verbose=False):return _ExportEstimatedMotion(self,verbose)
    def as_jit(self):return _ExportEstimatedMotion(self,False)

class _ExportEstimatedMotion(nn.Module):
    is_recurrent=False
    def __init__(self,model,verbose=False):
        super().__init__()
        self.obs_normalizer=deepcopy(model.obs_normalizer);self.mlp=deepcopy(model.mlp);self.skill_mlp=deepcopy(model.skill_mlp)
        for key in VELOCITY_KEYS[:-1]:self.register_buffer(key,getattr(model,key).detach().clone())
        self.reference_mode=model._reference_mode;self.velocity_mode=model._velocity_mode
        self.input_size=1129;self.verbose=verbose
    def forward(self,raw):
        latent=self.obs_normalizer(raw);base=self.mlp(latent)
        if self.reference_mode:return base
        gate=estimated_gate(raw,self._velocity_mean,self._velocity_std,self._velocity_weight,self._velocity_bias) if self.velocity_mode else balance_gate(raw)
        low=self.skill_mlp(latent)
        return torch.where(gate<=0.,base,torch.where(gate>=1.,low,base+gate*(low-base)))
    def get_dummy_inputs(self):return (torch.zeros(1,1129),)
    @property
    def input_names(self):return ['obs']
    @property
    def output_names(self):return ['actions']
    @torch.jit.export
    def reset(self):pass
