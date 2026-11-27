"""Mode-specific reset conditions without changing the running task's action defaults."""
import torch
from isaaclab.managers import SceneEntityCfg
from engineai_rl_lab.tasks.locomotion.amp import mdp
from .pose import STAND_RESET_HEIGHT


def reset_mixed_root(env,env_ids,pose_range,velocity_range,asset_cfg=SceneEntityCfg('robot')):
    term=env.command_manager.get_term('base_velocity')
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    stand=ids[term.stand_training_mask[ids]]
    robot=env.scene[asset_cfg.name]
    old=robot.data.default_root_state[stand,2].clone()
    robot.data.default_root_state[stand,2]=STAND_RESET_HEIGHT
    try:mdp.reset_root_state_uniform(env,ids,pose_range,velocity_range,asset_cfg)
    finally:robot.data.default_root_state[stand,2]=old


def reset_mixed_joints(env,env_ids,position_range,velocity_range,asset_cfg=SceneEntityCfg('robot')):
    mdp.reset_joints_by_scale(env,env_ids,position_range,velocity_range,asset_cfg)
    term=env.command_manager.get_term('base_velocity')
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    stand=ids[term.stand_training_mask[ids]]
    if not len(stand):return
    robot=env.scene[asset_cfg.name]
    q=term.stand_target[stand].clone()
    q*=torch.empty_like(q).uniform_(.95,1.05)
    q=torch.maximum(torch.minimum(q,robot.data.soft_joint_pos_limits[stand,:,1]),robot.data.soft_joint_pos_limits[stand,:,0])
    qvel=torch.empty_like(q).uniform_(-.05,.05)
    robot.write_joint_state_to_sim(q,qvel,env_ids=stand)
