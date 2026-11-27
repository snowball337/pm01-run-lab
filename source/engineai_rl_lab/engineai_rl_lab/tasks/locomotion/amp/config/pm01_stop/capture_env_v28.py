"""Restore the objective's zero-speed age and anchor as well as the physical state."""
import torch
from .capture_env_v26 import PM01DelayCaptureEnv


class PM01PhaseCaptureEnv(PM01DelayCaptureEnv):
    def _data(self):
        d=super()._data()
        if d.get('objective_state_version')!=1:raise ValueError('Phase-coherent RSI requires actual source clock/anchor annotations')
        return d

    def _restore_command(self,ids,sample):
        super()._restore_command(ids,sample)
        d=self._capture_data;t=self.command_manager.get_term('base_velocity')
        t._stand_count[ids]=d['objective_stand_count'][sample]
        t._stand_sums[ids]=0.
        t._capture_metric_count_offset[ids]=d['objective_stand_count'][sample]
        t._capture_metric_origin[ids]=self.scene.env_origins[ids,:2]
        t._capture_metric_drift[ids]=0.
        # The root's source XY is translated to the destination environment
        # origin. Apply exactly the same translation to the source anchor.
        t._stand_origin[ids]=d['objective_stand_origin'][sample]-d['root_pose'][sample,:2]+self.scene.env_origins[ids,:2]
        t._stand_origin_ready[ids]=d['objective_stand_origin_ready'][sample]
        if not hasattr(t,'_stop_settled_anchor_ready'):
            t._stop_settled_anchor_ready=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        t._stop_settled_anchor_ready[ids]=d['objective_stop_anchor_ready'][sample]
