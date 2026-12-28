import numpy as np
from scripts import train_sorting_act as act
env = act.make_env(device='cpu', task='sorting_shape_color')
for seed in (1621864651, 4208855053):
    env.reset(seed=seed)
    print('seed', seed, 'object_slots', [int(v) for v in env.object_slots], flush=True)
env.close()
