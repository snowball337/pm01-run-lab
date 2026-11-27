"""Reference-state initialization from actually simulated walking, not kinematic poses."""
from pathlib import Path
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz,quat_mul,quat_apply
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand import events


def data_for(env,state_path):
    if not hasattr(env,'_tail_rsi_data'):
        data=torch.load(Path(state_path),map_location='cpu',weights_only=False,mmap=True)
        if list(env.scene['robot'].joint_names)!=data['joint_names']:raise ValueError('RSI articulation order mismatch')
        env._tail_rsi_data={key:value.to(env.device) if torch.is_tensor(value) else value for key,value in data.items()}
        env._tail_rsi_index=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
    return env._tail_rsi_data


def reset_root(env,env_ids,pose_range,velocity_range,state_path,asset_cfg=SceneEntityCfg('robot')):
    events.reset_mixed_root(env,env_ids,pose_range,velocity_range,asset_cfg)
    t=env.command_manager.get_term('base_velocity');ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    ids=ids[t.stop_profile_mask[ids]]
    if not len(ids):return
    data=data_for(env,state_path);sample=torch.randint(len(data['joint_pos']),(len(ids),),device=env.device)
    env._tail_rsi_index[ids]=sample
    pose=data['root_pose'][sample].clone();velocity=data['root_velocity'][sample].clone()
    # Translate and yaw-rotate the entire recorded physical state coherently.
    yaw=torch.empty(len(ids),device=env.device).uniform_(*pose_range.get('yaw',(0.,0.)))
    rotation=quat_from_euler_xyz(torch.zeros_like(yaw),torch.zeros_like(yaw),yaw)
    pose[:,3:7]=quat_mul(rotation,pose[:,3:7])
    pose[:,0]=torch.empty_like(yaw).uniform_(*pose_range.get('x',(0.,0.)))
    pose[:,1]=torch.empty_like(yaw).uniform_(*pose_range.get('y',(0.,0.)))
    pose[:,:3]+=env.scene.env_origins[ids]
    velocity[:,:3]=quat_apply(rotation,velocity[:,:3]);velocity[:,3:6]=quat_apply(rotation,velocity[:,3:6])
    robot=env.scene[asset_cfg.name]
    robot.write_root_link_pose_to_sim(pose,env_ids=ids)
    robot.write_root_com_velocity_to_sim(velocity,env_ids=ids)


def reset_joints(env,env_ids,position_range,velocity_range,state_path,asset_cfg=SceneEntityCfg('robot')):
    events.reset_mixed_joints(env,env_ids,position_range,velocity_range,asset_cfg)
    t=env.command_manager.get_term('base_velocity');ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    ids=ids[t.stop_profile_mask[ids]]
    if not len(ids):return
    data=data_for(env,state_path);sample=env._tail_rsi_index[ids]
    env.scene[asset_cfg.name].write_joint_state_to_sim(data['joint_pos'][sample],data['joint_vel'][sample],env_ids=ids)
