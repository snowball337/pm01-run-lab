from isaaclab.utils import configclass
from .config_v26 import PM01DelayCaptureEnvCfg,PM01DelayCaptureRunnerCfg,PM01FullLowOnlyEnvCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg

PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_delay_capture_flat_pm01_v26/2026-10-30_15-46-59_delay_coherent_capture_600_seed42_v1/model_7599.pt'

@configclass
class PM01ContextCriticRunnerCfg(PM01DelayCaptureRunnerCfg):
    experiment_name='amp_stop_context_critic_flat_pm01_v27'
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups={**self.obs_groups,'critic':['critic','locomotion_context']}
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v27:PM01ContextCriticAMP'
        self.algorithm.critic_context_parent_checkpoint=PARENT
