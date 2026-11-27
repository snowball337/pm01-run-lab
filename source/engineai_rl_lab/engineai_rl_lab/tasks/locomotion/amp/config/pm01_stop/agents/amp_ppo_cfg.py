from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.agents.amp_ppo_cfg import PM01ConstrainedStandRunnerCfg

STANDING_PARENT='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/consolidation/model_2093_consolidated.pt'


@configclass
class PM01StopRunnerCfg(PM01ConstrainedStandRunnerCfg):
    experiment_name='amp_stop_stand_run_turn_flat_pm01_v1'
    max_iterations=1000
    save_interval=100
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm:PM01StopAMP'
        self.algorithm.stopping_stand_teacher_checkpoint=STANDING_PARENT
        self.algorithm.stopping_stand_anchor_coef=2.
        self.algorithm.stopping_run_anchor_coef=20.
