import numpy as np
import pytest
import torch

from chunk_bc import ChunkBCPolicy, ChunkVisualBC, masked_mse, sequence_indices, sequence_stats


def stats():
    return {'state_mean':[256.,256.],'state_std':[100.,100.],'delta_mean':[0.,0.],'delta_std':[10.,20.]}


def test_sequence_boundaries_and_padding():
    episode=np.array([0,0,0,1,1])
    previous,future,valid=sequence_indices(episode)
    np.testing.assert_array_equal(previous[0],[0,0])
    np.testing.assert_array_equal(previous[3],[3,3])
    np.testing.assert_array_equal(previous[4],[3,4])
    assert np.all(episode[future]==episode[:,None])
    assert np.all(episode[previous]==episode[:,None])
    np.testing.assert_array_equal(valid.sum(1),[3,2,1,2,1])
    assert future[2,0]==2 and valid[2,0] and not valid[2,1]


def test_padded_targets_do_not_affect_loss_or_gradient():
    pred=torch.zeros((1,8,2),requires_grad=True)
    target=torch.full((1,8,2),9999.)
    target[:,0]=1.
    valid=torch.zeros((1,8),dtype=torch.bool);valid[:,0]=True
    loss=masked_mse(pred,target,valid,torch.ones(2))
    assert loss.item()==pytest.approx(1.)
    loss.backward()
    assert torch.count_nonzero(pred.grad[:,1:])==0


def test_future_normalization_never_uses_other_episode():
    episodes=np.array([0,0,1,1])
    _,future,valid=sequence_indices(episodes)
    state=np.zeros((4,2),dtype=np.float32)
    action=np.array([[1.,1.],[3.,3.],[999.,999.],[999.,999.]],dtype=np.float32)
    result=sequence_stats(state,action,np.array([0,1]),future,valid)
    np.testing.assert_allclose(result['delta_mean'],[7/3,7/3])


def test_action_queue_keeps_fresh_observation_history():
    class FakePolicy:
        def __init__(self):self.histories=[]
        def __call__(self,images,states):
            self.histories.append(states.clone())
            return states[:,-1,None,:]+torch.arange(8).reshape(1,8,1)
    agent=ChunkBCPolicy.__new__(ChunkBCPolicy)
    agent.device='cpu';agent.execute_steps=2;agent.policy=FakePolicy();agent.reset()
    def obs(value):return {'pixels':np.full((96,96,3),value,dtype=np.uint8),'agent_pos':np.array([value,value],dtype=np.float32)}
    assert agent.needs_prediction()
    np.testing.assert_allclose(agent.act(obs(0)),[0,0])
    assert not agent.needs_prediction()
    np.testing.assert_allclose(agent.act(obs(1)),[1,1])
    assert agent.needs_prediction()
    agent.act(obs(2))
    assert len(agent.policy.histories)==2
    torch.testing.assert_close(agent.policy.histories[1],torch.tensor([[[1.,1.],[2.,2.]]]))
    agent.reset();agent.act(obs(9))
    torch.testing.assert_close(agent.policy.histories[-1],torch.full((1,2,2),9.))


def test_model_backward_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(2)
    model=ChunkVisualBC(stats())
    images=torch.randint(0,256,(2,2,3,96,96),dtype=torch.uint8)
    states=torch.full((2,2,2),256.)
    prediction=model(images,states)
    assert prediction.shape==(2,8,2)
    loss=masked_mse(prediction,torch.full((2,8,2),260.),torch.ones((2,8),dtype=torch.bool),model.delta_std)
    loss.backward()
    assert model.encoder[0].weight.grad is not None
    assert torch.isfinite(model.encoder[0].weight.grad).all()
    checkpoint=tmp_path/'model.pt'
    torch.save({'architecture':'two_frame_eight_action_bc_v1','stats':stats(),'state_dict':model.state_dict(),'execute_steps':2},checkpoint)
    agent=ChunkBCPolicy(checkpoint,'cpu')
    torch.testing.assert_close(agent.policy(images,states),prediction)


def test_noncontiguous_episode_rejected():
    with pytest.raises(ValueError,match='contiguous'):
        sequence_indices(np.array([0,1,0]))
