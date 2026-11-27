from isaaclab.utils import configclass
from .config_v3 import PM01StopV3EnvCfg,PM01StopV3RunnerCfg
from . import rewards_v4

V3_PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_stand_run_turn_flat_pm01_v3/2026-10-29_12-51-03_gentle_stop_continuous_600/model_3091.pt'
WALK_PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_velocity_flat_pm01/2026-10-19_23-53-30/model_19999.pt'
REHEARSAL='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/consolidation/teacher_rehearsal.pt'


@configclass
class PM01StopV4EnvCfg(PM01StopV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stopping_forward_error_l2.weight=-10.
        self.rewards.swing_foot_regression_l2.func=rewards_v4.stop_aware_regression


@configclass
class PM01StopV4RunnerCfg(PM01StopV3RunnerCfg):
    experiment_name='amp_stop_stand_run_turn_flat_pm01_v4'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v4:PM01StopV4AMP'
        self.algorithm.stopping_v3_checkpoint=V3_PARENT
        self.algorithm.stopping_walking_checkpoint=WALK_PARENT
        self.algorithm.stopping_run_rehearsal=REHEARSAL
        self.algorithm.stopping_walking_coef=2.
        self.algorithm.stopping_rehearsal_coef=20.


@configclass
class PM01StopV4OnlyEnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01StopV4StandRegressionEnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01StopV4RunRegressionEnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.
