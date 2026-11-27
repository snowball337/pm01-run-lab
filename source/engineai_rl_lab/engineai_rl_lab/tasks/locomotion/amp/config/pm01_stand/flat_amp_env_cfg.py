"""Standing foundation task with unchanged running dynamics and observation/action ABI."""
from isaaclab.managers import RewardTermCfg as RewTerm,TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.flat_amp_env_cfg import PM01RunTurnV2EnvCfg,V2RewardsCfg
from .command import PM01StandCommandCfg
from . import rewards,events
from engineai_rl_lab.tasks.locomotion.amp.amp_env_cfg import AmpTerminationsCfg


@configclass
class PM01StandRewardsCfg(V2RewardsCfg):
    standing_pose_exp=RewTerm(func=rewards.standing_pose_exp,weight=2.,params={'std':.10})
    standing_quiet_exp=RewTerm(func=rewards.standing_quiet_exp,weight=1.,params={'std':.30})
    standing_height_exp=RewTerm(func=rewards.standing_height_exp,weight=.5,params={'std':.035})
    standing_both_feet_contact=RewTerm(func=rewards.standing_contact,weight=.5)
    standing_upright_l2=RewTerm(func=rewards.standing_upright_l2,weight=-2.)
    standing_vertical_velocity_l2=RewTerm(func=rewards.standing_vertical_velocity_l2,weight=-.1)
    standing_xy_anchor_l2=RewTerm(func=rewards.standing_anchor_l2,weight=-.5,params={'scale':.05})


@configclass
class PM01StandRunEnvCfg(PM01RunTurnV2EnvCfg):
    rewards:PM01StandRewardsCfg=PM01StandRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity=PM01StandCommandCfg(asset_name='robot',
            resampling_time_range=(2.5,4.),heading_command=False,rel_standing_envs=0.,debug_vis=False,
            standing_fraction=.5,
            ranges=PM01StandCommandCfg.Ranges(lin_vel_x=(2.1,2.3),lin_vel_y=(0.,0.),ang_vel_z=(-.6,.6)))
        self.rewards.track_ang_vel_z_exp.params['std']=.30
        self.rewards.yaw_rate_error_l2.weight=-5.
        self.events.reset_base.func=events.reset_mixed_root
        self.events.reset_robot_joints.func=events.reset_mixed_joints
        # Foundation quality first. Mass, contact material and gains remain randomized;
        # disable large interval kicks and COM shifts for this standing stage.
        self.events.push_robot=None
        self.events.base_com=None


@configclass
class PM01StandOnlyEnvCfg(PM01StandRunEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.


@configclass
class PM01StandRunRegressionEnvCfg(PM01StandRunEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.


@configclass
class PM01ConstrainedStandRewardsCfg(PM01StandRewardsCfg):
    standing_pose_l2=RewTerm(func=rewards.standing_pose_l2,weight=-.5,params={'scale':.10})
    standing_height_l2=RewTerm(func=rewards.standing_height_l2,weight=-.5,params={'scale':.05})


@configclass
class PM01ConstrainedStandTerminationsCfg(AmpTerminationsCfg):
    standing_pose_invalid=DoneTerm(func=rewards.standing_pose_invalid,
        params={'minimum_height':.74,'maximum_pose_rms':.25,'grace_s':1.})


@configclass
class PM01ConstrainedStandRunEnvCfg(PM01StandRunEnvCfg):
    rewards:PM01ConstrainedStandRewardsCfg=PM01ConstrainedStandRewardsCfg()
    terminations:PM01ConstrainedStandTerminationsCfg=PM01ConstrainedStandTerminationsCfg()


@configclass
class PM01ConstrainedStandOnlyEnvCfg(PM01ConstrainedStandRunEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.


@configclass
class PM01ConstrainedStandRunRegressionEnvCfg(PM01ConstrainedStandRunEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
