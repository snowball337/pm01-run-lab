from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term


def stop_aware_regression(env,original_func,command_name,tolerance=.015,scale=.05):
    t=term(env)
    stopping=t.stop_profile_mask&(t.stop_elapsed>=t.stop_hold)
    return original_func(env,command_name=command_name,tolerance=tolerance,scale=scale)*(~stopping)
