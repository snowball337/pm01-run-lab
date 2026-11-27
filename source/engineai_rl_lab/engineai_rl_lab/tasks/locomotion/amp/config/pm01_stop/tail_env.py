"""Keep the last realized action at an RSI reset; physics always remains active."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env import PM01RunTurnV2Env


class PM01TailEnv(PM01RunTurnV2Env):
    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self,'_tail_rsi_data'):return
        t=self.command_manager.get_term('base_velocity')
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long);ids=ids[t.stop_profile_mask[ids]]
        action=self._tail_rsi_data['actions'][self._tail_rsi_index[ids]]
        for name in ['_action','_prev_action','_prev_prev_action']:
            value=getattr(self.action_manager,name,None)
            if value is not None:value[ids]=action
