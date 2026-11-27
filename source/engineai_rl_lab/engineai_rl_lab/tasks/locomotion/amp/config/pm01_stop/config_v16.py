from isaaclab.utils import configclass
from .config_v15 import PM01CaptureV15EnvCfg as PM01CaptureV16EnvCfg,PM01CaptureV15RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg


@configclass
class PM01CaptureV16RunnerCfg(PM01CaptureV15RunnerCfg):
    experiment_name='amp_stop_bounded_correction_flat_pm01_v16'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v16:PM01CorrectionActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v16:PM01StopV16AMP'
