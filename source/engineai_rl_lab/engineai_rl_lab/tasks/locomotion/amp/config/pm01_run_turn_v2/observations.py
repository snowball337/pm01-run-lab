"""One physical frame, one history buffer, one explicit flatten boundary."""
import torch
from engineai_rl_lab.tasks.locomotion.amp import mdp

FRAME_DIM=55
HISTORY_LENGTH=10
LAYOUT='frame_major_v2:ang3,pos23,vel23,lin3,gravity3'


def discriminator_frame(env):
    frame=torch.cat([mdp.base_ang_vel(env),mdp.discriminator_joint_pos(env),
                     mdp.discriminator_joint_vel(env),mdp.base_lin_vel(env),mdp.projected_gravity(env)],dim=-1)
    if frame.shape[-1]!=FRAME_DIM:
        raise ValueError(f'PM01 discriminator requires {FRAME_DIM} physical features, got {frame.shape}.')
    return frame


def pack_history(history,condition):
    if history.ndim!=3 or tuple(history.shape[1:])!=(HISTORY_LENGTH,FRAME_DIM):
        raise ValueError(f'Require explicit [N,10,55] physical history, got {tuple(history.shape)}; ambiguous flat input is rejected.')
    if condition.shape!=(history.shape[0],3):
        raise ValueError(f'Expected matching [N,3] command, got {condition.shape}.')
    return torch.cat([history.flatten(1),condition],dim=-1)


def complete_history_valid(env,command_name):
    term=env.command_manager.get_term(command_name)
    return (term._metric_step_count>=HISTORY_LENGTH).float().unsqueeze(-1)
