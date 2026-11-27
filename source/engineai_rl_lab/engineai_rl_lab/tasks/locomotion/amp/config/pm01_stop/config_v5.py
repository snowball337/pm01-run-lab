from isaaclab.utils import configclass
from .config_v4 import PM01StopV4EnvCfg,PM01StopV4RunnerCfg
from . import tail_events

ASSETS='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/tail_assets'


@configclass
class PM01TailV5EnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s=15.
        self.commands.base_velocity.stop_initial_speed=.5
        self.commands.base_velocity.stop_hold_s=(.5,1.)
        self.events.reset_base.func=tail_events.reset_root
        self.events.reset_base.params['state_path']=ASSETS+'/walking_rsi_states.pt'
        self.events.reset_robot_joints.func=tail_events.reset_joints
        self.events.reset_robot_joints.params.update(state_path=ASSETS+'/walking_rsi_states.pt',position_range=(1.,1.),velocity_range=(0.,0.))
        for name in ['physics_material','rigid_body_mass','actuator_gains','add_joint_default_pos','base_com','push_robot']:setattr(self.events,name,None)
        self.observations.policy.enable_corruption=False


@configclass
class PM01TailV5OnlyEnvCfg(PM01TailV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01FullStopV5EnvCfg(PM01StopV4EnvCfg):
    """Full qualification starts in the original running reset, never in RSI."""
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01TailV5RunnerCfg(PM01StopV4RunnerCfg):
    experiment_name='amp_stop_tail_curriculum_flat_pm01_v5'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v5:PM01StopV5AMP'
        self.algorithm.stopping_walking_coef=0.
        self.algorithm.stopping_braking_prefix=ASSETS+'/v3_braking_prefix.pt'
        self.algorithm.stopping_rsi_states=ASSETS+'/walking_rsi_states.pt'
        self.algorithm.stopping_braking_prefix_coef=10.
        self.algorithm.stopping_low_walk_replay=ASSETS+'/low_walk_replay.pt'
        self.algorithm.stopping_low_walk_rehearsal_coef=2.
        self.algorithm.stopping_rsi_recovery_replay=ASSETS+'/rsi_recovery_replay.pt'
        self.algorithm.stopping_rsi_recovery_coef=2.


@configclass
class PM01StandRegressionV5EnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01RunRegressionV5EnvCfg(PM01StopV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.
