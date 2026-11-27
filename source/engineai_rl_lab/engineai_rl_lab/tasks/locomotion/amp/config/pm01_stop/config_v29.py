from isaaclab.utils import configclass
from .config_v28 import PM01PhaseCaptureEnvCfg,PM01PhaseFullEnvCfg,PM01PhaseCaptureRunnerCfg,PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg,PARENT,BANK

ESTIMATOR='/home/qw/文档/leju_output/gmr_data/pm01_stand_20261029_090843/phase2_stop/stability_capture_20261030/authority_oracle_probe/calibrated_velocity_estimator.pt'

@configclass
class PM01EstimatedMotionRunnerCfg(PM01PhaseCaptureRunnerCfg):
    experiment_name='amp_stop_estimated_motion_flat_pm01_v29'
    def __post_init__(self):
        super().__post_init__()
        self.actor['class_name']='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.gated_model_v29:PM01EstimatedMotionActor'
        self.actor['velocity_estimator_path']=ESTIMATOR
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v29:PM01EstimatedMotionAMP'
        self.algorithm.velocity_gate_parent_checkpoint=PARENT
