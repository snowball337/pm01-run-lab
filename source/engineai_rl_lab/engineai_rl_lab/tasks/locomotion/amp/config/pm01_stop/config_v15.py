from isaaclab.utils import configclass
from .config_v14 import PM01CaptureV14EnvCfg,PM01CaptureV14RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
from .command_v15 import PM01SmoothStopCommand
@configclass
class PM01CaptureV15EnvCfg(PM01CaptureV14EnvCfg):
    def __post_init__(self):
        super().__post_init__();self.commands.base_velocity.class_type=PM01SmoothStopCommand;self.commands.base_velocity.stop_tail_speed=.6;self.commands.base_velocity.stop_heading_observation_gain=1.;self.commands.base_velocity.stop_deceleration_choices=(.3,.4,.5)
@configclass
class PM01CaptureV15RunnerCfg(PM01CaptureV14RunnerCfg):
    experiment_name='amp_stop_smooth_tail_flat_pm01_v15'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v15:PM01StopV15AMP'
        self.algorithm.stopping_capture_checkpoint='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_balance_authority_flat_pm01_v14/2026-10-29_18-29-56_scaled_capture_round5_200_std005/model_5182.pt'
        self.algorithm.stopping_capture_replays=['/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v15_smooth_stop/replay_nominal.pt', '/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v15_smooth_stop/replay_random43.pt']
