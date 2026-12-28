"""只读核实：eef_pos 与 tcp_pos 的固定结构偏移有多大，是否为常数。"""
import numpy as np, torch
from scripts.reinforcement_learning.skrl.residual_grasp_env import ResidualGraspEnv
env = ResidualGraspEnv(device='cpu', task='sorting_shape_color')
env.episode_count = 0; env.yaw_deg = 0.0
env.reset(seed=380000)
diffs = []
zero = np.zeros(env.action_space.shape, dtype=np.float32)
for _ in range(env.max_steps):
    _, _, term, trunc, _ = env.step(zero)
    st = env._last_obs['state']
    eef = st['manipulator']['eef_pos'].flatten().cpu().numpy()
    tcp = st['gripper']['tcp_pos'].flatten().cpu().numpy()
    diffs.append(tcp - eef)
    if bool(term) or bool(trunc): break
d = np.stack(diffs)
print('samples', len(d))
print('mean diff (m)', np.round(d.mean(0), 4), 'norm mm', round(float(np.linalg.norm(d.mean(0))*1000),1))
print('std  diff (m)', np.round(d.std(0), 5))
print('norm of per-step diff: mean %.1f mm  std %.2f mm  max %.1f mm' % (
    float(np.linalg.norm(d,axis=1).mean()*1000), float(np.linalg.norm(d,axis=1).std()*1000),
    float(np.linalg.norm(d,axis=1).max()*1000)))
env.close()
