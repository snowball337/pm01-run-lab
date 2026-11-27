import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.pose import STAND_HEIGHT


def blend(env):return (1-term(env).command[:,0]/.8).clamp(0,1)


def pose_exp(env,std=.10):
    t=term(env);ids=t.stand_joint_ids
    return torch.exp(-(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)/std**2)*blend(env)


def pose_l2(env,scale=.10):
    t=term(env);ids=t.stand_joint_ids
    return ((t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)/scale**2).clamp_max(100)*blend(env)


def height_exp(env,std=.035):
    t=term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return torch.exp(-(height-STAND_HEIGHT).square()/std**2)*blend(env)


def height_l2(env,scale=.05):
    t=term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return ((height-STAND_HEIGHT)/scale).square().clamp_max(25)*blend(env)


def xy_anchor_l2(env,scale=.05):
    t=term(env)
    if not hasattr(t,'_stop_settled_anchor_ready'):
        t._stop_settled_anchor_ready=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    t._stop_settled_anchor_ready[~t.standing_mask]=False
    fresh=t.stop_profile_mask&t.standing_mask&(t._stand_count*env.step_dt>=2.)&~t._stop_settled_anchor_ready
    t._stand_origin[fresh]=t.robot.data.root_pos_w[fresh,:2]
    t._stop_settled_anchor_ready[fresh]=True
    enabled=(~t.stop_profile_mask)|t._stop_settled_anchor_ready
    error=((t.robot.data.root_pos_w[:,:2]-t._stand_origin)/scale).square().sum(1).clamp_max(25)
    return error*t.standing_mask*t._stand_origin_ready*enabled


def stopping_forward_error_l2(env):
    t=term(env)
    return (t.robot.data.root_lin_vel_b[:,0]-t.command[:,0]).square()*t.stop_decelerating
