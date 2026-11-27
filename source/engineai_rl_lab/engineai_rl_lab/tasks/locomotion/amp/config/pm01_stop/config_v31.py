"""Isolated grouped terminal posture shaping and varied braking onset coverage."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg
from .config_v30 import PM01TerminalStaggerFullEnvCfg, PM01TerminalStaggerRunnerCfg
from .command_v31 import PM01LowerBodyStopCommand
from .rewards_v31 import terminal_hip_knee_pose_l2, terminal_ankle_pose_l2
from .rewards_v30 import terminal_feet_stagger_l2


@configclass
class PM01LowerBodyFullEnvCfg(PM01TerminalStaggerFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = PM01LowerBodyStopCommand
        self.commands.base_velocity.terminal_pose_activation_speed = .2
        self.commands.base_velocity.stop_hold_s = (5.4, 6.6)
        self.rewards.stop_terminal_hip_knee_pose_l2 = RewardTermCfg(
            func=terminal_hip_knee_pose_l2, weight=-.5,
            params={'command_name': 'base_velocity', 'scale': .2, 'cap': 25.})
        self.rewards.stop_terminal_ankle_pose_l2 = RewardTermCfg(
            func=terminal_ankle_pose_l2, weight=-.5,
            params={'command_name': 'base_velocity', 'scale': .2, 'cap': 25.})


@configclass
class PM01LowerBodyMixedEnvCfg(PM01LowerBodyFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction = .25
        self.commands.base_velocity.stopping_fraction = .50


@configclass
class PM01LowerBodyControlEnvCfg(PM01LowerBodyMixedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.stop_terminal_hip_knee_pose_l2.weight = 0.
        self.rewards.stop_terminal_ankle_pose_l2.weight = 0.


@configclass
class PM01LowerBodyStandEnvCfg(PM01LowerBodyFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction = 1.
        self.commands.base_velocity.stopping_fraction = 0.


@configclass
class PM01LowerBodyRunEnvCfg(PM01LowerBodyFullEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction = 0.
        self.commands.base_velocity.stopping_fraction = 0.


@configclass
class PM01LowerBodyRunnerCfg(PM01TerminalStaggerRunnerCfg):
    experiment_name = 'amp_stop_terminal_lower_body_flat_pm01_v31'


# New-bank RSI tasks are separate from the full-rollout evaluation tasks.
from .config_v28 import PM01PhaseCaptureEnvCfg

MULTI_ONSET_BANK = '/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/lower_body_v31_20261031_113842/multi_onset_arrival_states.pt'
MULTI_ONSET_PARENT = '/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_terminal_stagger_flat_pm01_v30/2026-10-31_09-20-49_terminal_stagger_stagger_200_seed42_v1/model_7849.pt'


@configclass
class PM01LowerBodyRSIEnvCfg(PM01PhaseCaptureEnvCfg):
    capture_rsi_path: str = MULTI_ONSET_BANK
    capture_source_checkpoint_sha256: str = '82c447525ad4f86d9421db4868d0f2c16ece073fb8af7387a02834bf0ce0ba9f'
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = PM01LowerBodyStopCommand
        self.commands.base_velocity.terminal_pose_activation_speed = .2
        self.commands.base_velocity.stop_deceleration_choices = (.4,)
        self.commands.base_velocity.stop_deceleration_range = (.4, .4)
        self.commands.base_velocity.stop_hold_s = (5.4, 6.6)
        self.rewards.stop_terminal_feet_stagger_l2 = RewardTermCfg(
            func=terminal_feet_stagger_l2,
            weight=-.5,params={'command_name':'base_velocity'})
        self.rewards.stop_terminal_hip_knee_pose_l2 = RewardTermCfg(
            func=terminal_hip_knee_pose_l2,weight=-.5,
            params={'command_name':'base_velocity','scale':.2,'cap':25.})
        self.rewards.stop_terminal_ankle_pose_l2 = RewardTermCfg(
            func=terminal_ankle_pose_l2,weight=-.5,
            params={'command_name':'base_velocity','scale':.2,'cap':25.})
        self.commands.base_velocity.terminal_stagger_activation_speed=.6
        self.commands.base_velocity.terminal_stagger_rest_tolerance=.10
        self.commands.base_velocity.terminal_stagger_stride_time=.20
        self.commands.base_velocity.terminal_stagger_scale=.05
        self.commands.base_velocity.terminal_stagger_cap=4.


@configclass
class PM01LowerBodyRSIRunnerCfg(PM01LowerBodyRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v31:PM01LowerBodyAMP'
        self.algorithm.capture_rsi_path=MULTI_ONSET_BANK
        self.algorithm.multi_onset_parent_checkpoint=MULTI_ONSET_PARENT
