from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp import mdp
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term
from .config_v15 import PM01CaptureV15EnvCfg,PM01CaptureV15RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg

def low_role_failure(env):
    t=term(env)
    return mdp.is_terminated(env)*(t.stop_profile_mask|t.stand_training_mask)

@configclass
class PM01FullLowMixedEnvCfg(PM01CaptureV15EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.standing_fraction=.25;self.commands.base_velocity.stopping_fraction=.50
        self.rewards.stopping_heading_normalized_l2.weight=-2.
        self.rewards.stopping_lateral_velocity_normalized_l2.weight=-1.
        self.rewards.stopping_failure.func=low_role_failure;self.rewards.stopping_failure.weight=-40000.

@configclass
class PM01FullLowOnlyEnvCfg(PM01FullLowMixedEnvCfg):
    def __post_init__(self):
        super().__post_init__();self.commands.base_velocity.standing_fraction=0.;self.commands.base_velocity.stopping_fraction=1.

@configclass
class PM01FullLowRunnerCfg(PM01CaptureV15RunnerCfg):
    experiment_name='amp_stop_full_low_skill_flat_pm01_v22'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v22:PM01FullLowActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v22:PM01FullLowSkillAMP'
        self.algorithm.learning_rate=1.e-5
        self.algorithm.stopping_exploration_std_max=.01
        self.algorithm.stopping_capture_kl_coef=.001;self.algorithm.stopping_static_kl_coef=.02
        self.algorithm.standing_policy_gradient_max_vx=2.05
