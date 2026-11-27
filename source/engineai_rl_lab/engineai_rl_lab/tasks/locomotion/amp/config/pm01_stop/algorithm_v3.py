"""Explicit v2->v3 reward migration. No PPO/AMP state reset or ABI change."""
from pathlib import Path
import hashlib,torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v2 import PM01StopV2AMP


class PM01StopV3AMP(PM01StopV2AMP):
    def __init__(self,*args,stopping_resume_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        source=Path(stopping_resume_checkpoint)
        self.stop_v2_parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest()
        self._stop_v2_parent=torch.load(source,map_location='cpu',mmap=True,weights_only=False)

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'stop_v2_parent_sha256'):
            result.update(stopping_version='gentle_stop_v3',stopping_v2_parent_sha256=self.stop_v2_parent_sha256,
                stopping_reward_version='continuous_velocity_cost_after_hold_pose_below_0.2_terminal_minus25_v3')
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='gentle_stop_v2':
            parent=self._stop_v2_parent
            if saved!=parent['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=parent['amp_state']['policy_iteration']:
                raise ValueError('Expected the explicitly selected v2 stopping parent')
            for key in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[key],parent[key]):raise ValueError('Unexpected v2 parent '+key)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],parent['amp_state']['discriminator_state_dict']):
                raise ValueError('Unexpected v2 discriminator')
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v3] Explicit continuous velocity/terminal-cost reward update; all training state retained',flush=True)
        return super().load(state,load_cfg,strict)
