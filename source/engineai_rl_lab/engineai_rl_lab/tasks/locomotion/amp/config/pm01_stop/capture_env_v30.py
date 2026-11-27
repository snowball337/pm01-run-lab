"""Use only measured 0.4m/s² states; retain each selected physical/history/FIFO row."""
import torch
from .capture_env_v28 import PM01PhaseCaptureEnv

class PM01TerminalStaggerCaptureEnv(PM01PhaseCaptureEnv):
    def _data(self):
        data=super()._data()
        if not getattr(self,'_fixed04_pool_ready',False):
            rates=data['command_stop_deceleration']
            index=torch.isclose(rates,torch.full_like(rates,.4),atol=1.e-6,rtol=0).nonzero().flatten()
            if not len(index):raise ValueError('No 0.4 states in phase-coherent RSI bank')
            count=len(rates)
            self._capture_data={key:(value[index].clone() if torch.is_tensor(value) and value.ndim and value.shape[0]==count else value) for key,value in data.items()}
            self._capture_data['source_bank_index']=index
            self.capture_pool_original_count=count;self.capture_pool_count=len(index)
            self._fixed04_pool_ready=True
            print('FIXED04_RSI_POOL',len(index),'/',count,flush=True)
        return self._capture_data
