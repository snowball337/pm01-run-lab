from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from .config_v24 import PM01CaptureRSIEnvCfg,PM01FullLowOnlyEnvCfg,PM01CaptureExplorationRunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
from .rewards_v25 import terminal_forward_velocity_l2

PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_capture_exploration_flat_pm01_v24/2026-10-30_13-57-13_capture_variance_floor_600_seed42_v1/model_7000.pt'

def add_capture_velocity(cfg):
    cfg.rewards.stopping_terminal_forward_velocity_normalized_l2=RewTerm(
        func=terminal_forward_velocity_l2,weight=-1.,params={'scale':.05,'onset_speed':.4})

@configclass
class PM01TerminalVelocityRSIEnvCfg(PM01CaptureRSIEnvCfg):
    def __post_init__(self):
        super().__post_init__();add_capture_velocity(self)

@configclass
class PM01TerminalVelocityFullEnvCfg(PM01FullLowOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__();add_capture_velocity(self)

@configclass
class PM01TerminalVelocityRunnerCfg(PM01CaptureExplorationRunnerCfg):
    experiment_name='amp_stop_terminal_velocity_flat_pm01_v25'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v25:PM01TerminalVelocityAMP'
        self.algorithm.terminal_velocity_parent_checkpoint=PARENT
