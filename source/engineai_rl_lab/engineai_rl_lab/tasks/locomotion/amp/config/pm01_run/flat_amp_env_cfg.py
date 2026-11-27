from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from engineai_rl_lab.tasks.locomotion.amp.amp_env_cfg import AmpRewardsCfg
from engineai_rl_lab.tasks.locomotion.amp.config.pm01.flat_amp_env_cfg import (
    PM01AmpObservationsCfg,
    PM01AMPFlatEnvCfg,
)
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run import command as run_command
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run import rewards as run_rewards


@configclass
class PM01RunRewardsCfg(AmpRewardsCfg):
    """Task rewards added only for the forward-running policy."""

    yaw_rate_error_l2 = RewTerm(
        func=run_rewards.yaw_rate_error_l2,
        weight=-0.5,
        params={"command_name": "base_velocity"},
    )


@configclass
class PM01RunAMPFlatEnvCfg(PM01AMPFlatEnvCfg):
    """Forward-only AMP running task for PM01 on a flat plane."""

    rewards: PM01RunRewardsCfg = PM01RunRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # The initial expert set only contains forward running. Do not ask the policy
        # to stand, strafe, or turn until matching expert motions are available.
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.class_type = run_command.PM01RunVelocityCommand
        self.commands.base_velocity.ranges.lin_vel_x = (2.1, 2.6)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

        # Running requires periodic vertical COM motion and flight phases. The walking
        # penalty (-0.75) directly opposes that behavior, so keep only a weak stabilizer.
        self.rewards.lin_vel_z_l2.weight = -0.1


@configclass
class PM01RunHeadingObservationsCfg(PM01AmpObservationsCfg):
    """Run observations extended with an observable world-heading tracking error."""

    @configclass
    class PolicyCfg(PM01AmpObservationsCfg.PolicyCfg):
        heading_error = ObsTerm(
            func=run_command.heading_error_observation,
            params={"command_name": "base_velocity"},
        )

    @configclass
    class CriticCfg(PM01AmpObservationsCfg.CriticCfg):
        heading_error = ObsTerm(
            func=run_command.heading_error_observation,
            params={"command_name": "base_velocity"},
        )

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class PM01RunHeadingRewardsCfg(PM01RunRewardsCfg):
    """Run task rewards with an additional world-heading closed-loop penalty."""

    heading_error_l2 = RewTerm(
        func=run_rewards.heading_error_l2,
        weight=-1.0,
        params={"command_name": "base_velocity"},
    )


@configclass
class PM01RunHeadingAMPFlatEnvCfg(PM01RunAMPFlatEnvCfg):
    """Forward-running task with observable closed-loop world-heading tracking."""

    observations: PM01RunHeadingObservationsCfg = PM01RunHeadingObservationsCfg()
    rewards: PM01RunHeadingRewardsCfg = PM01RunHeadingRewardsCfg()


@configclass
class PM01RunHeadingNaturalSwingRewardsCfg(PM01RunHeadingRewardsCfg):
    """Heading-closed-loop rewards with an anti-reversal swing-foot constraint."""

    swing_foot_regression_l2 = RewTerm(
        func=run_rewards.swing_foot_regression_l2,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "tolerance": 0.015,
            "scale": 0.05,
        },
    )


@configclass
class PM01RunHeadingNaturalSwingAMPFlatEnvCfg(PM01RunHeadingAMPFlatEnvCfg):
    """Forward run task that discourages a second reversal during foot swing."""

    rewards: PM01RunHeadingNaturalSwingRewardsCfg = PM01RunHeadingNaturalSwingRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # The dense biped air-time reward is useful for discovering flight, but at
        # weight 2.0 it can dominate swing shape and reward keeping a foot airborne.
        # AMP remains responsible for the expert-like duration and pose sequence.
        self.rewards.feet_air_time.weight = 0.5

