from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from .flat_amp_env_cfg import PM01StopEnvCfg
from .agents.amp_ppo_cfg import PM01StopRunnerCfg
from . import rewards_v2


@configclass
class PM01StopV2EnvCfg(PM01StopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.standing_pose_exp.func=rewards_v2.pose_exp
        self.rewards.standing_pose_l2.func=rewards_v2.pose_l2
        self.rewards.standing_height_exp.func=rewards_v2.height_exp
        self.rewards.standing_height_l2.func=rewards_v2.height_l2
        self.rewards.standing_xy_anchor_l2.func=rewards_v2.xy_anchor_l2
        self.rewards.stopping_forward_error_l2=RewTerm(func=rewards_v2.stopping_forward_error_l2,weight=-2.)
        self.terminations.standing_pose_invalid.params['grace_s']=3.


@configclass
class PM01StopV2RunnerCfg(PM01StopRunnerCfg):
    experiment_name='amp_stop_stand_run_turn_flat_pm01_v2'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v2:PM01StopV2AMP'
        self.algorithm.stopping_stand_anchor_coef=10.
        self.algorithm.stopping_run_anchor_coef=50.
        self.algorithm.stopping_exploration_std_max=.15


@configclass
class PM01StopV2OnlyEnvCfg(PM01StopV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01StopV2StandRegressionEnvCfg(PM01StopV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01StopV2RunRegressionEnvCfg(PM01StopV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.
