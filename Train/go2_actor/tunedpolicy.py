"""edgepolicy for candidates whose memory was fine-tuned on purpose.

The original class asserts that the memory equals the original network. That check
belongs to frozen-memory candidates only, so it is not applied here. Inputs, actions
and scoring are the same.
"""
import edgepolicy
import numpy as np
from edgepolicy import *  # noqa: F401,F403
from sim import T


class VisibleActor(edgepolicy.VisibleActor):
    def __call__(self, state, kv, h, c, delta=None):
        assert delta is not None, "use edgepolicy for the original model"
        if self.engine is None:
            self.path = delta.path
            self.engine = edgepolicy.open_model(self.path)
            print("ONNX_BINARY", self.path, flush=True)
        assert self.path == delta.path
        inputs = dict(obs=np.concatenate([state.cpu().numpy(), kv], 1), h_in=h[None].cpu().numpy(), c_in=c[None].cpu().numpy())
        raw, hr, cr = self.engine.run(None, inputs)
        original, _, _, z = self.teacher.run(None, inputs)
        delta.last = T(np.any(raw != original, 1, keepdims=True))
        self.i += 1
        return T(raw), T(hr[0]), T(cr[0]), T(z)
