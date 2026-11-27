from isaaclab.utils import configclass
from .config_v9 import PM01CaptureV9EnvCfg as PM01CaptureV10EnvCfg,PM01CaptureV9RunnerCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
@configclass
class PM01CaptureV10RunnerCfg(PM01CaptureV9RunnerCfg):
    experiment_name='amp_stop_skill_exploration_flat_pm01_v10'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v10:PM01SkillExplorationActor'
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v10:PM01StopV10AMP'
