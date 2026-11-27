from isaaclab.utils import configclass
from .config_v8 import PM01CaptureV8EnvCfg as PM01CaptureV9EnvCfg,PM01CaptureV8RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg

@configclass
class PM01CaptureV9RunnerCfg(PM01CaptureV8RunnerCfg):
    experiment_name='amp_stop_rehearsal_flat_pm01_v9'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v9:PM01StopV9AMP'
        self.algorithm.learning_rate=3.e-6
        self.algorithm.stopping_braking_prefix_coef=0.
        self.algorithm.stopping_low_walk_rehearsal_coef=0.
        self.algorithm.stopping_rsi_recovery_coef=0.
        self.algorithm.stopping_capture_checkpoint='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_incoming_capture_flat_pm01_v8/2026-10-29_16-16-21_scaled_capture_round2_200_std005/model_4187.pt'
        self.algorithm.stopping_capture_replays=['/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v9_capture_rehearsal/replay_nominal.pt', '/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v9_capture_rehearsal/replay_random43.pt']
        self.algorithm.stopping_capture_rehearsal_coef=10.
