from isaaclab.utils import configclass
from .config_v5 import PM01TailV5EnvCfg,PM01TailV5OnlyEnvCfg,PM01FullStopV5EnvCfg,PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg,PM01TailV5RunnerCfg


@configclass
class PM01GatedV6RunnerCfg(PM01TailV5RunnerCfg):
    experiment_name='amp_stop_gated_skill_flat_pm01_v6'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model:PM01GatedActor'
        self.actor['skill_hidden_dims']=[1024,512,256]
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v6:PM01StopV6AMP'
