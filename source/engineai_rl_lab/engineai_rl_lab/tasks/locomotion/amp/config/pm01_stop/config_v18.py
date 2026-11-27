from isaaclab.utils import configclass
from .config_v17 import PM01CaptureV17EnvCfg as PM01CaptureV18EnvCfg,PM01CaptureV17RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV18RunnerCfg(PM01CaptureV17RunnerCfg):
    experiment_name='amp_stop_consistent_correction_flat_pm01_v18'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v18:PM01StopV18AMP'
