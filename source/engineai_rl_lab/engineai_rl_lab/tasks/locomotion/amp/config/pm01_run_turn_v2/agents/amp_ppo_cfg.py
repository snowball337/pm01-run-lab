from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.agents.amp_ppo_cfg import PM01RunTurnFlatAMPPPORunnerCfg


REFERENCE='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_run_heading_natural_symmetric_velocity_flat_pm01/2026-10-23_14-23-22_warmstart4000_symmetric_1000_seed42_v1/model_1600.pt'


@configclass
class PM01RunTurnV2RunnerCfg(PM01RunTurnFlatAMPPPORunnerCfg):
    experiment_name='amp_run_turn_natural_symmetric_velocity_flat_pm01_v2'
    max_iterations=2000
    save_interval=100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.algorithm:PM01RunTurnV2AMP'
        self.algorithm.learning_rate=3e-5
        self.algorithm.schedule='fixed'
        self.algorithm.reference_checkpoint=REFERENCE
        self.algorithm.reference_loss_coef=.05


@configclass
class PM01RunTurnV2StraightRunnerCfg(PM01RunTurnV2RunnerCfg):
    experiment_name='amp_run_turn_repair_straight_flat_pm01_v2'
