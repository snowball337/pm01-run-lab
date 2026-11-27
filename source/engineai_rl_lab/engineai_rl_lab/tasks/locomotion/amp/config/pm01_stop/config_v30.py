"""Isolated terminal-stagger shaping; no actor/AMP/PPO or actuator changes."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg
from .config_v28 import PM01PhaseFullEnvCfg, PM01PhaseCaptureEnvCfg
from .config_v29 import PM01EstimatedMotionRunnerCfg
from .command_v30 import PM01TerminalStaggerStopCommand
from .rewards_v30 import terminal_feet_stagger_l2


def _configure(cfg):
    command=cfg.commands.base_velocity
    command.class_type=PM01TerminalStaggerStopCommand
    command.stop_deceleration_choices=(.4,)
    command.stop_deceleration_range=(.4,.4)
    command.terminal_stagger_activation_speed=.6
    command.terminal_stagger_rest_tolerance=.10
    command.terminal_stagger_stride_time=.20
    command.terminal_stagger_scale=.05
    command.terminal_stagger_cap=4.
    cfg.rewards.stop_terminal_feet_stagger_l2=RewardTermCfg(
        func=terminal_feet_stagger_l2,weight=-.5,params={'command_name':'base_velocity'})


@configclass
class PM01TerminalStaggerFullEnvCfg(PM01PhaseFullEnvCfg):
    def __post_init__(self):
        super().__post_init__();_configure(self)


@configclass
class PM01TerminalStaggerMixedEnvCfg(PM01TerminalStaggerFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=.25
        self.commands.base_velocity.stopping_fraction=.50


@configclass
class PM01TerminalStaggerStandEnvCfg(PM01TerminalStaggerFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=1.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01TerminalStaggerRunEnvCfg(PM01TerminalStaggerFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=0.
        self.commands.base_velocity.stopping_fraction=0.


@configclass
class PM01TerminalStaggerRunnerCfg(PM01EstimatedMotionRunnerCfg):
    experiment_name='amp_stop_terminal_stagger_flat_pm01_v30'


@configclass
class PM01TerminalStaggerRSIEnvCfg(PM01PhaseCaptureEnvCfg):
    def __post_init__(self):
        super().__post_init__();_configure(self)
