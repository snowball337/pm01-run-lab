from isaaclab.utils import configclass
from .config_v24 import PM01CaptureRSIEnvCfg,PM01FullLowOnlyEnvCfg,PM01CaptureExplorationRunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg

BANK='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/stability_capture_20261030/v26/capture_delay_states.pt'
PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_capture_exploration_flat_pm01_v24/2026-10-30_13-57-13_capture_variance_floor_600_seed42_v1/model_7000.pt'

@configclass
class PM01DelayCaptureEnvCfg(PM01CaptureRSIEnvCfg):
    capture_rsi_path:str=BANK

@configclass
class PM01DelayCaptureRunnerCfg(PM01CaptureExplorationRunnerCfg):
    experiment_name='amp_stop_delay_capture_flat_pm01_v26'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v26:PM01DelayCaptureAMP'
        self.algorithm.capture_rsi_path=BANK
        self.algorithm.delay_capture_parent_checkpoint=PARENT
