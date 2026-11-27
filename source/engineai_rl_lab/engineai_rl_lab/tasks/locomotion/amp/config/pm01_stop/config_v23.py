from isaaclab.utils import configclass
from .config_v22 import PM01FullLowMixedEnvCfg, PM01FullLowOnlyEnvCfg, PM01FullLowRunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg, PM01RunRegressionV5EnvCfg

BANK='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/stability_capture_20261030/capture_states.pt'
PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_full_low_skill_flat_pm01_v22/2026-10-30_01-47-09_full_low_continuous_round6_2000_std001/model_6200.pt'

@configclass
class PM01CaptureRSIEnvCfg(PM01FullLowMixedEnvCfg):
    capture_rsi_path:str=BANK
    capture_rsi_probability:float=.75
    def __post_init__(self):
        super().__post_init__()
        # Short recovery episodes provide repeated arrivals; 25% of stopping
        # episodes still begin at the original running reset.
        self.episode_length_s=20.
        self.commands.base_velocity.stop_hold_s=(6.,6.)

@configclass
class PM01CaptureRSIRunnerCfg(PM01FullLowRunnerCfg):
    experiment_name='amp_stop_capture_rsi_flat_pm01_v23'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v23:PM01CaptureRSIAMP'
        self.algorithm.capture_rsi_path=BANK
        self.algorithm.capture_parent_checkpoint=PARENT
