"""Training-only late-stop initializations; full-stop evaluation never uses RSI.

Restore physical state, command phase, previous actions and measured observation
history together. No root/pose forcing occurs after the reset boundary.
"""
import math
from pathlib import Path
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env import PM01RunTurnV2Env


class PM01CaptureRSIEnv(PM01RunTurnV2Env):
    def _data(self):
        if not hasattr(self, '_capture_data'):
            d=torch.load(Path(self.cfg.capture_rsi_path),map_location='cpu',weights_only=False,mmap=True)
            if d['joint_names']!=self.scene['robot'].joint_names:raise ValueError('Capture RSI articulation order mismatch')
            self._capture_data={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in d.items()}
            self._capture_pending=torch.full((self.num_envs,),-1,device=self.device,dtype=torch.long)
            self.capture_sample_index=self._capture_pending.clone()
        return self._capture_data

    def _restore_command(self,ids,sample):
        d=self._capture_data;t=self.command_manager.get_term('base_velocity')
        for key,value in d.items():
            if key.startswith('command_'):getattr(t,key[8:])[ids]=value[sample]
        t._stop_reference_ready[ids]=True
        t._pose_reference_valid[ids]=True
        yaw=t._yaw_from_quat_wxyz(t.robot.data.root_quat_w)[ids]
        t._episode_start_yaw[ids]=yaw;t._previous_root_yaw[ids]=yaw
        t._episode_start_xy[ids]=t.robot.data.root_pos_w[ids,:2]
        t.stop_decelerating[ids]=t.vel_command_b[ids,0]>0
        t.is_standing_env[ids]=t.standing_mask[ids]
        # Start metric/anchor warmup at this new physical reset, not at the
        # elapsed time of the source recording. Never import old episode sums.

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        if not getattr(self.cfg,'capture_rsi_path',None) or not len(env_ids):return
        d=self._data();t=self.command_manager.get_term('base_velocity')
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        self._capture_pending[ids]=-1;self.capture_sample_index[ids]=-1
        ids=ids[t.stop_profile_mask[ids]]
        ids=ids[torch.rand(len(ids),device=self.device)<self.cfg.capture_rsi_probability]
        if not len(ids):return
        sample=torch.randint(len(d['joint_pos']),(len(ids),),device=self.device)
        r=self.scene['robot'];pose=d['root_pose'][sample].clone()
        pose[:,:2]=0.;pose[:,:3]+=self.scene.env_origins[ids]
        r.write_root_link_pose_to_sim(pose,env_ids=ids)
        r.write_root_com_velocity_to_sim(d['root_velocity'][sample],env_ids=ids)
        r.write_joint_state_to_sim(d['joint_pos'][sample],d['joint_vel'][sample],env_ids=ids)
        self.action_manager._action[ids]=d['action'][sample]
        self.action_manager._prev_action[ids]=d['previous_action'][sample]
        if hasattr(self.action_manager,'_prev_prev_action'):
            self.action_manager._prev_prev_action[ids]=d['policy'][sample,966:989]
        self._restore_command(ids,sample)
        self._capture_pending[ids]=sample;self.capture_sample_index[ids]=sample

    def _finish_capture_reset(self):
        if not hasattr(self,'_capture_pending'):return
        ids=(self._capture_pending>=0).nonzero().flatten()
        if not len(ids):return
        sample=self._capture_pending[ids];d=self._capture_data
        self._restore_command(ids,sample)
        manager=self.observation_manager
        for group in ['policy','critic']:
            offset=0
            for name,dim in zip(manager.active_terms[group],manager.group_obs_term_dim[group]):
                width=math.prod(dim)
                buffer=manager._group_obs_term_history_buffer[group].get(name)
                if buffer is not None:
                    if buffer._buffer is None:raise RuntimeError('Observation buffer was not initialized before capture restoration')
                    history=d[group][sample,offset:offset+width].reshape(len(ids),buffer.max_length,-1)
                    if history.shape[2:]!=buffer._buffer.shape[2:]:raise ValueError('Capture history shape mismatch '+group+'/'+name)
                    chronological=history.transpose(0,1)
                    buffer._buffer[:,ids]=torch.roll(chronological,shifts=buffer._pointer+1-buffer.max_length,dims=0)
                    buffer._num_pushes[ids]=buffer.max_length
                offset+=width
            if offset!=d[group].shape[1]:raise ValueError('Capture observation layout changed '+group)
        self._capture_pending[ids]=-1
        self.obs_buf=manager.compute(update_history=False)
        self.capture_last_restore_error=max(float((self.obs_buf[g][ids]-d[g][sample]).abs().max()) for g in ['policy','critic'])

    def reset(self,*args,**kwargs):
        _,extras=super().reset(*args,**kwargs)
        self._finish_capture_reset()
        return self.obs_buf,extras

    def step(self,actions):
        _,reward,terminated,truncated,extras=super().step(actions)
        self._finish_capture_reset()
        return self.obs_buf,reward,terminated,truncated,extras
