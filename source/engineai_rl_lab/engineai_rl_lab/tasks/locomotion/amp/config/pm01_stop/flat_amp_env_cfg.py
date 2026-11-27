from isaaclab.managers import ObservationGroupCfg as ObsGroup,ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.flat_amp_env_cfg import PM01ConstrainedStandRunEnvCfg
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.flat_amp_env_cfg import V2ObservationsCfg
from .command import PM01StopCommandCfg,locomotion_context
from . import rewards


@configclass
class StopObservationsCfg(V2ObservationsCfg):
    @configclass
    class ContextCfg(ObsGroup):
        context=ObsTerm(func=locomotion_context)
        def __post_init__(self):
            self.enable_corruption=False;self.concatenate_terms=True
    locomotion_context:ContextCfg=ContextCfg()


@configclass
class PM01StopEnvCfg(PM01ConstrainedStandRunEnvCfg):
    observations:StopObservationsCfg=StopObservationsCfg()
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s=30.
        self.commands.base_velocity=PM01StopCommandCfg(asset_name='robot',resampling_time_range=(2.5,4.),
            heading_command=False,rel_standing_envs=0.,debug_vis=False,
            ranges=PM01StopCommandCfg.Ranges(lin_vel_x=(2.1,2.3),lin_vel_y=(0.,0.),ang_vel_z=(-.6,.6)))
        self.rewards.standing_pose_exp.func=rewards.deceleration_pose_exp
        self.rewards.standing_pose_l2.func=rewards.deceleration_pose_l2
        self.rewards.standing_height_exp.func=rewards.deceleration_height_exp
        self.rewards.standing_height_l2.func=rewards.deceleration_height_l2
        self.terminations.standing_pose_invalid.func=rewards.stopping_pose_invalid
        for name,wrapper in [('feet_air_time',rewards.gated_air_time),('swing_foot_regression_l2',rewards.gated_regression)]:
            cfg=getattr(self.rewards,name)
            cfg.params=dict(cfg.params,original_func=cfg.func)
            cfg.func=wrapper


@configclass
class PM01StopOnlyEnvCfg(PM01StopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=1.


@configclass
class PM01StopStandRegressionEnvCfg(PM01StopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01StopRunRegressionEnvCfg(PM01StopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.
