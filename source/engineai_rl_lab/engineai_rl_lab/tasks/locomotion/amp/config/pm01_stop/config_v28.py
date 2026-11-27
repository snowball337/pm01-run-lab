from isaaclab.utils import configclass
from .config_v26 import PM01DelayCaptureEnvCfg,PM01DelayCaptureRunnerCfg,PM01FullLowOnlyEnvCfg
from .config_v5 import PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
from .command_v28 import PM01PhaseCoherentStopCommand

BANK='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/stability_capture_20261030/v28/capture_phase_states.pt'
PARENT='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_delay_capture_flat_pm01_v26/2026-10-30_15-46-59_delay_coherent_capture_600_seed42_v1/model_7599.pt'

@configclass
class PM01PhaseCaptureEnvCfg(PM01DelayCaptureEnvCfg):
    capture_rsi_path:str=BANK
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type=PM01PhaseCoherentStopCommand

@configclass
class PM01PhaseFullEnvCfg(PM01FullLowOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type=PM01PhaseCoherentStopCommand

@configclass
class PM01PhaseCaptureRunnerCfg(PM01DelayCaptureRunnerCfg):
    experiment_name='amp_stop_phase_capture_flat_pm01_v28'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v28:PM01PhaseCaptureAMP'
        self.algorithm.capture_rsi_path=BANK
        self.algorithm.phase_capture_parent_checkpoint=PARENT
