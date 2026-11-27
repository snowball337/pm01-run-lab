"""Existing full low-speed head with shared authority/trust guard accessors."""
from .gated_model_v14 import PM01BalanceActor,balance_gate
class PM01FullLowActor(PM01BalanceActor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.distribution.std_param.requires_grad_(False)
    @property
    def steering_head(self):
        # Property only: no duplicate module registration or checkpoint keys.
        return self.skill_mlp
    def action_std(self,raw):
        gate=balance_gate(raw)*0. if self._reference_mode else balance_gate(raw)
        return (self.distribution.std_param[None,:]*gate).clamp_min(.001)
