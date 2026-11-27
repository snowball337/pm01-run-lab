from isaaclab.managers import ObservationGroupCfg as ObsGroup,ObservationTermCfg as ObsTerm,RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp import mdp
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.flat_amp_env_cfg import (
    PM01RunTurnAMPFlatEnvCfg,PM01RunTurnObservationsCfg,PM01RunTurnRewardsCfg)
from .command import PM01RunTurnV2CommandCfg
from . import observations,rewards


@configclass
class PhysicalHistoryCfg(ObsGroup):
    frame=ObsTerm(func=observations.discriminator_frame)

    def __post_init__(self):
        self.enable_corruption=False
        self.concatenate_terms=True
        self.concatenate_dim=-1
        self.history_length=10
        self.flatten_history_dim=False


@configclass
class V2ObservationsCfg(PM01RunTurnObservationsCfg):
    @configclass
    class ValidCfg(ObsGroup):
        valid=ObsTerm(func=observations.complete_history_valid,params={'command_name':'base_velocity'})
        def __post_init__(self):
            self.enable_corruption=False;self.concatenate_terms=True

    @configclass
    class PolicyCommandCfg(ObsGroup):
        command=ObsTerm(func=mdp.generated_commands,params={'command_name':'base_velocity'})
        def __post_init__(self):
            self.enable_corruption=False;self.concatenate_terms=True

    amp_valid:ValidCfg=ValidCfg()
    policy_command:PolicyCommandCfg=PolicyCommandCfg()


@configclass
class V2RewardsCfg(PM01RunTurnRewardsCfg):
    feet_order_l2=RewTerm(func=rewards.feet_order_l2,weight=-.5,
        params={'command_name':'base_velocity','minimum_separation':.03,'scale':.05})
    swing_foot_regression_l2=RewTerm(func=rewards.current_swing_regression_l2,weight=-.5,
        params={'command_name':'base_velocity','tolerance':.015,'scale':.05})


@configclass
class PM01RunTurnV2EnvCfg(PM01RunTurnAMPFlatEnvCfg):
    observations:V2ObservationsCfg=V2ObservationsCfg()
    rewards:V2RewardsCfg=V2RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Replace the whole group AFTER inherited term pinning. One physical-frame
        # term prevents independent per-feature history flattening by construction.
        self.observations.disc=PhysicalHistoryCfg()
        self.commands.base_velocity=PM01RunTurnV2CommandCfg(asset_name='robot',
            resampling_time_range=(2.5,4.),heading_command=False,rel_standing_envs=0.,debug_vis=False,
            ranges=PM01RunTurnV2CommandCfg.Ranges(lin_vel_x=(2.1,2.3),lin_vel_y=(0.,0.),ang_vel_z=(-.6,.6)))


@configclass
class PM01RunTurnV2StraightEnvCfg(PM01RunTurnV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.ang_vel_z=(0.,0.)
        self.commands.base_velocity.straight_fraction=1.
