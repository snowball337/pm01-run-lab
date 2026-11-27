from isaaclab.utils import configclass
from .config_v10 import PM01CaptureV10EnvCfg
from .config_v11 import PM01CaptureV11RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
from .command_v12 import PM01ObservableCaptureCommand
@configclass
class PM01CaptureV12EnvCfg(PM01CaptureV10EnvCfg):
    def __post_init__(self):
        super().__post_init__();self.commands.base_velocity.class_type=PM01ObservableCaptureCommand
@configclass
class PM01CaptureV12RunnerCfg(PM01CaptureV11RunnerCfg):
    experiment_name='amp_stop_observable_heading_flat_pm01_v12'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v12:PM01StopV12AMP'
        self.algorithm.stopping_capture_replays=['/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v12_heading_observation/replay_nominal.pt', '/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v12_heading_observation/replay_random43.pt']
