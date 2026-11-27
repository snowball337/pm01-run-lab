from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run.agents.amp_ppo_cfg import (
    PM01RunHeadingNaturalSymmetricFlatAMPPPORunnerCfg,
)


@configclass
class PM01RunTurnFlatAMPPPORunnerCfg(PM01RunHeadingNaturalSymmetricFlatAMPPPORunnerCfg):
    experiment_name = 'amp_run_turn_natural_symmetric_velocity_flat_pm01'
    save_interval = 200
    max_iterations = 2000

    def __post_init__(self):
        super().__post_init__()
        self.amp.dataset_path = '/home/qw/文档/leju_output/gmr_data/pm01_run_turn_design_20261028_132842/expert/dataset.yaml'
        self.amp.condition_dim = 3
        self.amp.amp_condition_group = 'amp_command'
        self.amp.flatten_history_dim = True
        self.amp.task_style_lerp = .5
        self.algorithm.learning_rate = 1e-4
        self.algorithm.class_name = 'engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.algorithm:PM01RunTurnAMP'
