"""Dense physical velocity capture; task-only and confined to late stopping."""
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term


def terminal_forward_velocity_l2(env,scale=.05,onset_speed=.4):
    t=term(env)
    active=t.stop_profile_mask&(t.stop_elapsed>=t.stop_hold)
    blend=(1.-t.command[:,0].clamp_min(0.)/onset_speed).clamp(0.,1.)
    error=(t.robot.data.root_lin_vel_b[:,0]-t.command[:,0])/scale
    return error.square().clamp_max(100.)*blend*active
