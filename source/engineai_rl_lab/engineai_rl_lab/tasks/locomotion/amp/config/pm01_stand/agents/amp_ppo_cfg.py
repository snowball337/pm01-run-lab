from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.agents.amp_ppo_cfg import PM01RunTurnV2RunnerCfg

PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_run_turn_natural_symmetric_velocity_flat_pm01_v2/2026-10-29_01-19-00_turn_tracking_std030_yawl2w5_stage4_200/model_1495.pt'


@configclass
class PM01StandRunnerCfg(PM01RunTurnV2RunnerCfg):
    experiment_name='amp_stand_run_turn_flat_pm01_v1'
    max_iterations=1000
    save_interval=100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm:PM01StandAMP'
        self.algorithm.standing_run_teacher_checkpoint=PARENT
        self.algorithm.standing_run_anchor_coef=2.
        self.algorithm.standing_action_prior_coef=.02


@configclass
class PM01ConstrainedStandRunnerCfg(PM01StandRunnerCfg):
    experiment_name='amp_stand_run_turn_flat_pm01_v2'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.standing_action_prior_coef=.20
        self.algorithm.standing_allow_objective_update=True
        self.algorithm.standing_only_policy_gradient=True
        self.algorithm.standing_policy_gradient_max_vx=.1
