import numpy as np
import pytest
import torch

from bc import BCPolicy, VisualBC, split_indices, training_stats


def stats():
    return {"state_mean":[256.,256.], "state_std":[100.,100.], "delta_mean":[2.,-3.], "delta_std":[10.,20.]}


def test_episode_split_is_disjoint_complete_and_reproducible():
    ids=np.repeat(np.arange(10),5)
    train,validation,split=split_indices(ids)
    assert set(ids[train]).isdisjoint(ids[validation])
    assert sorted(np.r_[train,validation].tolist()) == list(range(50))
    assert len(split['train_episodes'])==8
    assert split==split_indices(ids)[2]


def test_normalization_excludes_validation_values():
    state=np.array([[0.,0.],[2.,4.],[10000.,10000.]],dtype=np.float32)
    action=state+np.array([[1.,2.],[3.,4.],[9999.,9999.]],dtype=np.float32)
    result=training_stats(state,action,np.array([0,1]))
    np.testing.assert_allclose(result['state_mean'],[1,2])
    np.testing.assert_allclose(result['delta_mean'],[2,3])


def test_tiny_model_backward_and_checkpoint_inference(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model=VisualBC(stats())
    image=torch.randint(0,256,(2,3,96,96),dtype=torch.uint8)
    state=torch.tensor([[256.,200.],[100.,400.]])
    target=state+torch.tensor([[10.,20.],[-10.,-20.]])
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    original=model.head[-1].weight.detach().clone()
    loss=((model(image,state)-target)/model.delta_std).square().mean()
    optimizer.zero_grad(); loss.backward()
    assert model.encoder[0].weight.grad is not None
    assert torch.isfinite(model.encoder[0].weight.grad).all()
    optimizer.step()
    assert not torch.equal(original,model.head[-1].weight)
    checkpoint=tmp_path/'best.pt'
    torch.save({'stats':stats(),'state_dict':model.state_dict()},checkpoint)
    adapter=BCPolicy(checkpoint,'cpu')
    obs={'pixels':image[0].permute(1,2,0).numpy(),'agent_pos':state[0].numpy()}
    model.eval()
    with torch.no_grad():
        expected=model(image[:1],state[:1])[0].clamp(0,512).numpy()
    np.testing.assert_allclose(adapter.act(obs),expected,rtol=1e-5,atol=1e-4)
    assert adapter.needs_prediction()


def test_split_requires_multiple_episodes():
    with pytest.raises(ValueError):
        split_indices(np.zeros(5,dtype=int))
