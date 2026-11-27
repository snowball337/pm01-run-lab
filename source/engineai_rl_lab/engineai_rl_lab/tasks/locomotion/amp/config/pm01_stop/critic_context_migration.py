"""Preserve the old critic function while adding four train-only context inputs."""
from copy import deepcopy
import torch

CONTEXT_STD=(1.,1.,10.,.1)

def expand_critic_and_adam(source):
    old=source['critic_state_dict'];weight=old['mlp.0.weight']
    if weight.shape!=(512,1132):raise ValueError('Expected selected1132-feature PM01 critic')
    critic=dict(old);critic['mlp.0.weight']=torch.cat([weight,weight.new_zeros(512,4)],dim=1)
    scale=weight.new_tensor(CONTEXT_STD)[None,:]
    for key,extra in [('obs_normalizer._mean',torch.zeros_like(scale)),('obs_normalizer._std',scale),('obs_normalizer._var',scale.square())]:
        if old[key].shape!=(1,1132):raise ValueError('Unexpected critic normalization shape '+key)
        critic[key]=torch.cat([old[key],extra.to(old[key])],dim=1)
    optimizer=deepcopy(source['optimizer_state_dict'])
    if [len(g['params']) for g in optimizer['param_groups']]!=[17,8]:raise ValueError('Expected unchanged actor17/critic8 Adam groups')
    index=optimizer['param_groups'][1]['params'][0]
    for key,value in optimizer['state'].get(index,{}).items():
        if torch.is_tensor(value) and value.shape==weight.shape:
            optimizer['state'][index][key]=torch.cat([value,value.new_zeros(512,4)],dim=1)
    return critic,optimizer
