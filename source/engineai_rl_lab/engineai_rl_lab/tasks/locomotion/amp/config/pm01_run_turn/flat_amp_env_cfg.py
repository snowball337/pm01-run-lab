from isaaclab.managers import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run.flat_amp_env_cfg import (
    PM01RunHeadingNaturalSwingAMPFlatEnvCfg, PM01RunHeadingObservationsCfg,
    PM01RunHeadingNaturalSwingRewardsCfg,
)
from . import command, rewards


@configclass
class PM01RunTurnObservationsCfg(PM01RunHeadingObservationsCfg):
    @configclass
    class AmpCommandCfg(ObsGroup):
        velocity_commands = ObsTerm(func=command.completed_interval_command,
                                   params={'command_name': 'base_velocity'})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    amp_command: AmpCommandCfg = AmpCommandCfg()


@configclass
class PM01RunTurnRewardsCfg(PM01RunHeadingNaturalSwingRewardsCfg):
    heading_error_l2 = RewTerm(func=rewards.straight_heading_error_l2, weight=-1.,
                              params={'command_name': 'base_velocity'})
    swing_foot_regression_l2 = RewTerm(func=rewards.straight_swing_regression_l2, weight=-.5,
        params={'command_name': 'base_velocity', 'tolerance': .015, 'scale': .05})


@configclass
class PM01RunTurnAMPFlatEnvCfg(PM01RunHeadingNaturalSwingAMPFlatEnvCfg):
    observations: PM01RunTurnObservationsCfg = PM01RunTurnObservationsCfg()
    rewards: PM01RunTurnRewardsCfg = PM01RunTurnRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = command.PM01RunTurnVelocityCommandCfg(
            asset_name='robot', resampling_time_range=(2.5,4.), heading_command=False,
            rel_standing_envs=0., debug_vis=False,
            ranges=command.UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(2.1,2.5), lin_vel_y=(0.,0.), ang_vel_z=(-.8,.8)))
        self.observations.disc.flatten_history_dim = True
        self.rewards.flat_orientation_l2.func = rewards.turn_aware_orientation_l2
        self.rewards.flat_orientation_l2.params = {'command_name': 'base_velocity', 'max_lean_deg': 18.}
        self.rewards.joint_deviation_waist.func = rewards.turn_aware_waist_deviation_l1
        self.rewards.joint_deviation_waist.params['command_name'] = 'base_velocity'
        self.rewards.joint_deviation_waist.params['turn_scale'] = .25
