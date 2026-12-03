"""Fixed-goal acceleration interface to the existing nonlinear payload MPC."""

import numpy as np

import params
from .mpc_constraints import MaxAcceleration, MaxPayloadVelocity
from .payload_mpc import PayloadStateMPC, payload_mpc_settings


class MPC:
    """Construct once with a full 16-state goal; solve from each measured state.

    ``solve(x)`` returns world-frame XYZ acceleration excluding gravity.
    The underlying nonlinear solver and predictions are available as ``engine``.
    This interface has no terrain inputs or terrain-following mode.
    """

    def __init__(self, x_B):
        self.x_B = np.asarray(x_B, dtype=float).copy()
        if self.x_B.shape != (16,) or not np.isfinite(self.x_B).all():
            raise ValueError("MPC goal must be a finite 16-state vector.")
        self.engine = PayloadStateMPC(
            payload_mpc_settings(horizon=params.N, period=params.DT_MPC,
                                 integration_dt=params.DT_SIM, delta_input_weights=(0, 0, 0)),
            constraints=[MaxPayloadVelocity(params.MAX_PAYLOAD_SPEED),
                         MaxAcceleration(params.MAX_ACCELERATION)],
        )

    def solve(self, x) -> np.ndarray:
        return self.engine.compute_acceleration(x, self.x_B)
