"""Freeze the selected full capture actor; add moving-only roll/yaw corrections."""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Normal
from .gated_model_v19 import PM01DirectCorrectionActor

STEERING_IDS=(1,2,5,7,8,11,12)

def steering_gate(raw):
    speed=raw[:,1125].clamp_min(0.)
    return (((2.05-speed)/.25).clamp(0.,1.)*(speed/.15).clamp(0.,1.)).unsqueeze(1)

class PM01SteeringActor(PM01DirectCorrectionActor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for p in self.parameters():p.requires_grad_(False)
        self.steering_head=nn.Linear(1129,7)
        nn.init.zeros_(self.steering_head.weight);nn.init.zeros_(self.steering_head.bias)
        self.register_buffer('steering_projection',torch.nn.functional.one_hot(torch.tensor(STEERING_IDS),23).float())

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if 'steering_head.weight' not in state_dict:
            current=self.state_dict()
            steer={k for k in current if k.startswith('steering_head.') or k=='steering_projection'}
            direct={k for k in current if k.startswith('correction_mlp.') or k=='correction_bounds'}
            full19=set(current)-steer;full14=full19-direct
            legacy={k for k in full14 if not k.startswith('skill_mlp.') and k!='_reference_only'}
            if set(state_dict) not in (full19,full14,legacy):raise ValueError('Unexpected steering source/teacher keys')
            current.update(state_dict)
            if set(state_dict)==legacy:current['_reference_only']=torch.tensor(True)
            state_dict=current
        result=nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)
        self._reference_mode=bool(self._reference_only.item());return result

    def source_mean(self,obs):
        return PM01DirectCorrectionActor.forward(self,obs,stochastic_output=False)

    def action_std(self,raw):
        return (steering_gate(raw)*self.steering_projection.sum(0)[None,:]*.01).clamp_min(.001)

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=torch.cat([obs[group] for group in self.obs_groups],dim=-1)
        source=self.source_mean(obs)
        if self._reference_mode:mean=source
        else:
            correction=torch.tanh(self.steering_head(self.obs_normalizer(raw)))@self.steering_projection
            mean=source+.05*steering_gate(raw)*correction
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean);self.distribution._distribution=Normal(mean,self.action_std(raw))
            return self.distribution.sample()
        return mean

    def as_onnx(self,verbose=False):return _ExportSteering(self,super().as_onnx(verbose),verbose)
    def as_jit(self):return self.as_onnx(False)

class _ExportSteering(nn.Module):
    is_recurrent=False
    def __init__(self,model,core,verbose=False):
        super().__init__();self.core=core;self.obs_normalizer=deepcopy(model.obs_normalizer)
        self.steering_head=deepcopy(model.steering_head);self.register_buffer('steering_projection',model.steering_projection.clone())
        self.reference_mode=model._reference_mode;self.input_size=1129;self.verbose=verbose
    def forward(self,raw):
        source=self.core(raw)
        if self.reference_mode:return source
        correction=torch.tanh(self.steering_head(self.obs_normalizer(raw)))@self.steering_projection
        return source+.05*steering_gate(raw)*correction
    def get_dummy_inputs(self):return (torch.zeros(1,1129),)
    @property
    def input_names(self):return ['obs']
    @property
    def output_names(self):return ['actions']
    @torch.jit.export
    def reset(self):pass
