from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from .config_v6 import PM01GatedV6RunnerCfg
from .config_v5 import PM01FullStopV5EnvCfg,PM01StandRegressionV5EnvCfg,PM01RunRegressionV5EnvCfg
from . import rewards_v8
from .command_v8 import PM01CaptureCommand

@configclass
class PM01CaptureV8EnvCfg(PM01FullStopV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        for name in ['physics_material','rigid_body_mass','actuator_gains','add_joint_default_pos','base_com','push_robot']:setattr(self.events,name,None)
        self.observations.policy.enable_corruption=False
        self.commands.base_velocity.class_type=PM01CaptureCommand
        self.rewards.stopping_lateral_velocity_normalized_l2=RewTerm(func=rewards_v8.lateral_velocity_l2,weight=-.5,params={'scale':.05})
        self.rewards.stopping_heading_normalized_l2=RewTerm(func=rewards_v8.heading_l2,weight=-.5,params={'scale':.10})
        self.rewards.stopping_capture_pose_normalized_l2=RewTerm(func=rewards_v8.capture_pose_l2,weight=-1.,params={'scale':.08})

@configclass
class PM01CaptureV8RunnerCfg(PM01GatedV6RunnerCfg):
    experiment_name='amp_stop_incoming_capture_flat_pm01_v8'
    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name='engineai_rl_lab.tasks.locomotion.amp.config.pm01_stop.algorithm_v8:PM01StopV8AMP'
        self.algorithm.stopping_exploration_std_max=.05
        self.algorithm.learning_rate=1.e-5
        self.algorithm.stopping_v6_checkpoint='/home/qw/engineai_rl_ws/engineai_rl_lab/logs/rsl_rl/amp_stop_gated_skill_flat_pm01_v6/2026-10-29_15-42-48_full_braking_curriculum_400/model_3789.pt'
