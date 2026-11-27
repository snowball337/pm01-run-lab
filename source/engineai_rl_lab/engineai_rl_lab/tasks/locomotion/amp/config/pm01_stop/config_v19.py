from isaaclab.utils import configclass
from .config_v17 import PM01CaptureV17EnvCfg as PM01CaptureV19EnvCfg,PM01CaptureV17RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV19RunnerCfg(PM01CaptureV17RunnerCfg):
    experiment_name='amp_stop_direct_correction_flat_pm01_v19'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v19:PM01DirectCorrectionActor'
        self.algorithm.symmetry_cfg.use_mirror_loss=False
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v19:PM01StopV19AMP'
