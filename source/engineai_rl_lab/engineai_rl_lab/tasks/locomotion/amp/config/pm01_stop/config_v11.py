from isaaclab.utils import configclass
from .config_v10 import PM01CaptureV10EnvCfg as PM01CaptureV11EnvCfg,PM01CaptureV10RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV11RunnerCfg(PM01CaptureV10RunnerCfg):
    experiment_name='amp_stop_reference_kl_flat_pm01_v11'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v11:PM01StopV11AMP'
        self.algorithm.stopping_capture_rehearsal_coef=0.
        self.algorithm.stopping_capture_kl_coef=1.
