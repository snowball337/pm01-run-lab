"""Restore actor history and the actual actuator FIFO/lag together at RSI reset."""
import torch
from .capture_env_v23 import PM01CaptureRSIEnv

class PM01DelayCaptureEnv(PM01CaptureRSIEnv):
    def _data(self):
        d=super()._data()
        if not hasattr(self,'_capture_delay_schema_checked'):
            if d.get('format_version')!=2:raise ValueError('Delay-coherent RSI requires format2')
            if d['delay_actuator_names']!=list(self.scene['robot'].actuators):raise ValueError('Capture actuator schema changed')
            for group in ['policy','critic']:
                actual=list(zip(self.observation_manager.active_terms[group],self.observation_manager.group_obs_term_dim[group]))
                if actual!=d['observation_terms'][group]:raise ValueError('Capture observation term order changed')
            self._capture_delay_schema_checked=True
        return d

    def _finish_capture_reset(self):
        if not hasattr(self,'_capture_pending'):return
        ids=(self._capture_pending>=0).nonzero().flatten()
        sample=self._capture_pending[ids].clone()
        super()._finish_capture_reset()
        if not len(ids):return
        # Do this AFTER reset's scene.write_data_to_sim()/forward and history
        # reconstruction: those operations may themselves append actuator targets.
        error=0.
        for name,actuator in self.scene['robot'].actuators.items():
            for short in ['positions','velocities','efforts']:
                delay=getattr(actuator,short+'_delay_buffer');buffer=delay._circular_buffer
                history=self._capture_data[f'delay_{name}_{short}_history'][sample]
                lag=self._capture_data[f'delay_{name}_{short}_lag'][sample]
                if history.shape[1]!=buffer.max_length:raise ValueError('Capture actuator FIFO length mismatch')
                if buffer._buffer is None:
                    buffer._buffer=torch.zeros((buffer.max_length,self.num_envs,*history.shape[2:]),device=self.device,dtype=history.dtype)
                    buffer._pointer=0
                if buffer._buffer.shape[2:]!=history.shape[2:]:raise ValueError('Capture actuator joint order/shape mismatch')
                delay.set_time_lag(lag,ids)
                buffer._buffer[:,ids]=torch.roll(history.transpose(0,1),shifts=buffer._pointer+1-buffer.max_length,dims=0)
                buffer._num_pushes[ids]=buffer.max_length
                error=max(error,float((buffer.buffer[ids]-history).abs().max()),float((delay.time_lags[ids]-lag).abs().max()))
        self.capture_delay_restore_error=error
