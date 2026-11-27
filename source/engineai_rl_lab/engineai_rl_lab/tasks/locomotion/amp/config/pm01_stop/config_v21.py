from isaaclab.utils import configclass
from .config_v20 import PM01CaptureV20EnvCfg as PM01CaptureV21EnvCfg,PM01CaptureV20RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV21RunnerCfg(PM01CaptureV20RunnerCfg):
    experiment_name='amp_stop_trust_steering_flat_pm01_v21'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v21:PM01StopV21AMP'
        self.algorithm.trust_parent_checkpoint='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_steering_only_flat_pm01_v20/2026-10-29_23-31-43_scaled_capture_round1_200_std005/model_5978.pt'
