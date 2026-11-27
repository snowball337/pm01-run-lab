from isaaclab.utils import configclass
from .config_v23 import PM01CaptureRSIEnvCfg,PM01CaptureRSIRunnerCfg
from .config_v22 import PM01FullLowOnlyEnvCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg

PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_capture_rsi_flat_pm01_v23/2026-10-30_13-28-57_capture_arrival_curriculum_400_seed42_v1/model_6599.pt'

@configclass
class PM01CaptureExplorationRunnerCfg(PM01CaptureRSIRunnerCfg):
    experiment_name='amp_stop_capture_exploration_flat_pm01_v24'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v24:PM01CaptureExplorationActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v24:PM01CaptureExplorationAMP'
        self.algorithm.capture_exploration_parent_checkpoint=PARENT
