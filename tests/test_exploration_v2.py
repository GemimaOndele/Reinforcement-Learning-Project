"""Synthetic contract tests, not scientific performance evidence."""
import numpy as np
import pytest
import torch
from src.agents.reinforce import ReinforceAgent, ReinforceConfig, Trajectory, act_in_env
from src.environment.region_selection import RegionSelectionEnv
from src.training.reinforce import collect_episode

def make_env(mode="confidence", **kwargs):
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    image[12:48,20:80] = 255
    def predict(obs):
        p = .4 + .5 * float(obs.mean()) / 255.
        return np.array([p, (1-p)*.6, (1-p)*.4, 0, 0, 0])
    return RegionSelectionEnv([image], predict, labels=[0] if mode=="label" else None,
        reward_mode=mode, initial_window_ratio=1., relative_reward=True,
        enforce_action_mask=True, **kwargs)

def test_geometry_and_first_stop():
    env=make_env()
    _,info=env.reset(seed=42)
    assert info["window_xyxy"]==(0,0,100,60)
    assert env.action_mask().tolist()==[True,True,True,True,True,False]
    with pytest.raises(ValueError,match="Invalid action"):
        env.step(5)
    _,_,terminated,truncated,info=env.step(4)
    assert not terminated and not truncated
    assert env.action_mask()[5]
    assert info["window_xyxy"] != (0,0,100,60)

def test_mask_is_used_in_sampling_and_update(tmp_path):
    env=make_env(max_steps=3)
    agent=ReinforceAgent(ReinforceConfig(mask_invalid_actions=True,entropy_coef=.01))
    obs,_=env.reset(seed=43)
    mask=env.action_mask()
    probs=agent.action_distribution(obs,mask).probs.detach().cpu().numpy()[0]
    assert np.all(probs[~mask]==0) and probs[mask].sum()==pytest.approx(1)
    assert np.all(probs[mask]>0)
    assert mask[act_in_env(agent,obs,env,True)]
    traj,_=collect_episode(env,agent,seed=43)
    assert mask[traj.actions[0]]
    assert all(m[a] for m,a in zip(traj.masks,traj.actions))
    assert np.isfinite(agent.update([traj]))
    f=tmp_path/"v2.pt";agent.save(f)
    restored=ReinforceAgent.load(f)
    assert restored.config.mask_invalid_actions
    with pytest.raises(ValueError,match="mask"):
        restored.act(obs,True)
    with pytest.raises(ValueError,match="masked action"):
        agent.update([Trajectory([obs],[5],[0.], [mask])])

def test_relative_reward_and_label_free_roi_selection():
    train=make_env("label",max_steps=2,step_cost=.01,terminal_bonus=.1)
    valid=make_env(max_steps=2,step_cost=.01,terminal_bonus=.1)
    train.reset(seed=44); valid.reset(seed=44)
    total=0.
    for a in [4,5]:
        _,r,_,_,it=train.step(a); total+=r
        _,_,_,_,iv=valid.step(a)
    assert it["best_window_xyxy"]==iv["best_window_xyxy"]
    assert valid.labels is None
    gain=float(it["classifier_probabilities"][0])-it["baseline_score"]
    assert total==pytest.approx(gain-.02,abs=1e-6)

def test_entropy_term_has_expected_sign():
    torch.manual_seed(42)
    obs=np.zeros((224,224,3),dtype=np.uint8)
    mask=np.array([True,True,False,False,False,False])
    a=ReinforceAgent(ReinforceConfig(mask_invalid_actions=True,entropy_coef=.1))
    trajectory=Trajectory([obs],[0],[0.],[mask])
    expected=-.1*a.action_distribution(obs,mask).entropy().item()
    assert a.update([trajectory])==pytest.approx(expected,abs=1e-6)
