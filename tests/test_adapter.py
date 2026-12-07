import numpy as np
import torch
from policy_adapter import PushTPolicy


def test_legacy_normalization_and_action_inverse():
    adapter = PushTPolicy.__new__(PushTPolicy)
    adapter.device = "cpu"
    adapter.norm = {
        "normalize_inputs.buffer_observation_image.mean": torch.full((3,1,1),0.5),
        "normalize_inputs.buffer_observation_image.std": torch.full((3,1,1),0.5),
        "normalize_inputs.buffer_observation_state.min": torch.tensor([0.,0.]),
        "normalize_inputs.buffer_observation_state.max": torch.tensor([512.,512.]),
        "unnormalize_outputs.buffer_action.min": torch.tensor([0.,0.]),
        "unnormalize_outputs.buffer_action.max": torch.tensor([512.,512.]),
    }
    class FakePolicy:
        def select_action(self,batch):
            assert batch['observation.image'].shape == (1,3,96,96)
            assert torch.allclose(batch['observation.image'],torch.ones(1,3,96,96))
            assert torch.allclose(batch['observation.state'],torch.tensor([[0.,-1.]]))
            return torch.tensor([[-1.,1.]])
    adapter.policy=FakePolicy()
    observation={'pixels':np.full((96,96,3),255,dtype=np.uint8),'agent_pos':np.array([256.,0.])}
    np.testing.assert_allclose(adapter.act(observation),[0.,512.])
