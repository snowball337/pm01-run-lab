"""Full-state migration into an actor with a frozen accepted backbone."""
from copy import deepcopy
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v5 import PM01StopV5AMP


def widened_tensor(value,input_duplicate,output_duplicate,weight=False,moment=False):
    out=value.clone()
    if output_duplicate:out=torch.cat([out,out],dim=0)
    if input_duplicate:out=torch.cat([out,out],dim=1)/ (1. if moment else 2.)
    return out


class PM01StopV6AMP(PM01StopV5AMP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.gated_version='frozen_qualified_backbone_skill_v6'
        keep=self._prefix_x[:,1125]<=1.8
        self._prefix_x=self._prefix_x[keep];self._prefix_y=self._prefix_y[keep]

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'gated_version'):
            result.update(stopping_version=self.gated_version,stopping_backbone_sha256=self.stop_parent_digest,
                stopping_actor_architecture='frozen512_256_128_plus_skill1024_512_256_one_graph',
                stopping_gate='vx>=2.05_zero;quiet_stand_pose_rms<=0.08_tiltxy<=0.16_zero;continuous_blend_v1')
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='gentle_stop_v3':
            parent=self._v3_parent
            if saved!=parent['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=parent['amp_state']['policy_iteration']:
                raise ValueError('Gated migration requires the selected v3 source')
            for key in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[key],parent[key]):raise ValueError('Unexpected gated source '+key)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],parent['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected gated source discriminator')
            source=state['actor_state_dict'];backbone=self._stop_parent['actor_state_dict']
            for key in source:
                if key.startswith('obs_normalizer.') and not torch.equal(source[key].cpu(),backbone[key].cpu()):raise ValueError('Backbone and skill observation normalization differ')
            actor_state=deepcopy(self.actor.state_dict())
            for key,value in backbone.items():actor_state[key]=value
            actor_state['distribution.std_param']=source['distribution.std_param']
            actor_state['_reference_only']=torch.tensor(False)
            layer_specs={0:(False,True),2:(True,True),4:(True,True),6:(True,False)}
            for layer,(in_dup,out_dup) in layer_specs.items():
                w=source[f'mlp.{layer}.weight'];b=source[f'mlp.{layer}.bias']
                wide=widened_tensor(w,in_dup,out_dup,weight=True)
                if in_dup:
                    # Equal and opposite split perturbations preserve the exact
                    # forward function but break identical-neuron symmetry.
                    half=wide.shape[1]//2;noise=torch.randn_like(wide[:,:half])*.0003
                    wide[:,:half]+=noise;wide[:,half:]-=noise
                actor_state[f'skill_mlp.{layer}.weight']=wide
                actor_state[f'skill_mlp.{layer}.bias']=widened_tensor(b,False,out_dup)
            incoming=dict(state);incoming['actor_state_dict']=actor_state
            old_opt=state['optimizer_state_dict'];new_opt=deepcopy(self.optimizer.state_dict())
            if len(old_opt['param_groups'])!=1 or len(new_opt['param_groups'])!=1:raise ValueError('Expected audited single Adam parameter group')
            old_ids=old_opt['param_groups'][0]['params'];new_ids=new_opt['param_groups'][0]['params']
            if len(old_ids)!=17 or len(new_ids)!=25:raise ValueError('Unexpected actor/critic parameter order')
            new_opt['param_groups'][0].update({key:value for key,value in old_opt['param_groups'][0].items() if key!='params'})
            new_opt['state']={}
            for old,new in list(zip(old_ids[:9],new_ids[:9]))+list(zip(old_ids[9:],new_ids[17:])):
                if old in old_opt['state']:new_opt['state'][new]=deepcopy(old_opt['state'][old])
            for i,(name,parameter) in enumerate(self.actor.skill_mlp.named_parameters()):
                old_id=old_ids[i+1];new_id=new_ids[i+9]
                if old_id not in old_opt['state']:continue
                entry=deepcopy(old_opt['state'][old_id]);layer=int(name.split('.')[0]);in_dup,out_dup=layer_specs[layer]
                for key,value in list(entry.items()):
                    if torch.is_tensor(value) and value.ndim>0:
                        is_weight=name.endswith('weight')
                        expanded=widened_tensor(value,in_dup if is_weight else False,out_dup,moment=True)
                        if in_dup and is_weight:expanded/=4. if key=='exp_avg_sq' else 2.
                        entry[key]=expanded
                new_opt['state'][new_id]=entry
            incoming['optimizer_state_dict']=new_opt
            incoming['amp_state']=dict(state['amp_state']);incoming['amp_state']['metadata']=self._checkpoint_metadata()
            incoming['stopping_walking_teacher']=self.walking_teacher.state_dict()
            state=incoming
            print('[STOP v6] Frozen qualified backbone, function-preserving widened skill initialization, retained critic/AMP and mapped Adam state',flush=True)
        return super().load(state,load_cfg,strict)
