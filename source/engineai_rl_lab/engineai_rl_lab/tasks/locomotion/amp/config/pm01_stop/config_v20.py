from isaaclab.utils import configclass
from .config_v19 import PM01CaptureV19EnvCfg as PM01CaptureV20EnvCfg,PM01CaptureV19RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV20RunnerCfg(PM01CaptureV19RunnerCfg):
    experiment_name='amp_stop_steering_only_flat_pm01_v20'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v20:PM01SteeringActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v20:PM01StopV20AMP'
        self.algorithm.steering_parent_checkpoint='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_direct_correction_flat_pm01_v19/2026-10-29_23-09-12_scaled_capture_round3_200_std005/model_5779.pt'
