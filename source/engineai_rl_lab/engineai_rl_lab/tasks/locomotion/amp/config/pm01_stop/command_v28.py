"""Keep the restored objective clock separate from new-window metric means."""
import torch
from .command_v15 import PM01SmoothStopCommand


class PM01PhaseCoherentStopCommand(PM01SmoothStopCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._capture_metric_count_offset=torch.zeros_like(self._stand_count)
        self._capture_metric_origin=torch.zeros_like(self._stand_origin)
        self._capture_metric_drift=torch.zeros_like(self._stand_count)

    def _update_metrics(self):
        super()._update_metrics()
        if not hasattr(self,'_capture_metric_count_offset'):return
        restored=self._capture_metric_count_offset>0
        if restored.any():
            # The reward uses the original physical anchor. The logging metric
            # starts a fresh measurement window at the training reset boundary.
            drift=(self.robot.data.root_pos_w[:,:2]-self._capture_metric_origin).norm(dim=1)
            self._capture_metric_drift[restored]=torch.maximum(self._capture_metric_drift[restored],drift[restored])
            self.metrics['stand_xy_drift_max'][restored]=self._capture_metric_drift[restored]

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        if hasattr(self,'_capture_metric_count_offset'):
            # Parent reset divides the NEW sums by the NEW sample count before
            # clearing both. Do not import old sums or dilute the metric mean.
            self._stand_count[env_ids]-=self._capture_metric_count_offset[env_ids]
            self._stand_count[env_ids]=self._stand_count[env_ids].clamp_min(0.)
        result=super().reset(env_ids)
        if hasattr(self,'_capture_metric_count_offset'):
            self._capture_metric_count_offset[env_ids]=0.
            self._capture_metric_drift[env_ids]=0.
        return result
