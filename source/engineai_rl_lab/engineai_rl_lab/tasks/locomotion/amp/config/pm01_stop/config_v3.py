from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from .config_v2 import PM01StopV2EnvCfg,PM01StopV2RunnerCfg
from . import rewards_v3

V2_PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_stand_run_turn_flat_pm01_v2/2026-10-29_12-36-16_gentle_stop_bounded_400/model_2492.pt'


@configclass
class PM01StopV3EnvCfg(PM01StopV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stopping_forward_error_l2.func=rewards_v3.stopping_forward_error_l2
        self.rewards.standing_pose_exp.func=rewards_v3.pose_exp
        self.rewards.standing_pose_l2.func=rewards_v3.pose_l2
        self.rewards.standing_pose_l2.params['scale']=.20
        # RewardManager multiplies weights by dt=.01 and AMP task weight=.5:
        # -5000 therefore produces an explicit -25 task-mixture terminal cost.
        self.rewards.stopping_failure=RewTerm(func=rewards_v3.stopping_failure,weight=-5000.)


@configclass
class PM01StopV3RunnerCfg(PM01StopV2RunnerCfg):
    experiment_name='amp_stop_stand_run_turn_flat_pm01_v3'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v3:PM01StopV3AMP'
        self.algorithm.stopping_resume_checkpoint=V2_PARENT


@configclass
class PM01StopV3OnlyEnvCfg(PM01StopV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01StopV3StandRegressionEnvCfg(PM01StopV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01StopV3RunRegressionEnvCfg(PM01StopV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.
