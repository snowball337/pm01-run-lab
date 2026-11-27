from isaaclab.utils import configclass
from .config_v12 import PM01CaptureV12EnvCfg,PM01CaptureV12RunnerCfg
from .command_v13 import PM01PersistentCaptureCommand
@configclass
class PM01CaptureV13EnvCfg(PM01CaptureV12EnvCfg):
    def __post_init__(self):
        super().__post_init__();self.commands.base_velocity.class_type=PM01PersistentCaptureCommand
@configclass
class PM01CaptureV13RunnerCfg(PM01CaptureV12RunnerCfg):
    experiment_name='amp_stop_persistent_heading_flat_pm01_v13'
