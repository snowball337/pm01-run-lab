from isaaclab.utils import configclass
from .config_v13 import PM01CaptureV13EnvCfg as PM01CaptureV14EnvCfg
from .config_v11 import PM01CaptureV11RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV14RunnerCfg(PM01CaptureV11RunnerCfg):
    experiment_name='amp_stop_balance_authority_flat_pm01_v14'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v14:PM01BalanceActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v14:PM01StopV14AMP'
        self.algorithm.stopping_capture_replays=['/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v14_balance_authority/replay_nominal.pt', '/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/v14_balance_authority/replay_random43.pt']
        self.algorithm.stopping_static_replay='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/consolidation/teacher_rehearsal.pt'
        self.algorithm.stopping_static_kl_coef=1.
