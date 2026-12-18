#!/usr/bin/env python3
"""把 NutAssemblyRound RL 适配器/配置装进 FluxVLA（云端 /root/FluxVLA）。"""
import shutil
from pathlib import Path

FV = Path('/root/FluxVLA')
HERE = Path(__file__).resolve().parent

# 1) observation adapter
shutil.copyfile(HERE / 'nut_insert_adapter.py',
                FV / 'fluxvla/datasets/adapters/nut_insert.py')
p = FV / 'fluxvla/datasets/adapters/__init__.py'
s = p.read_text()
if 'NutInsertRLAdapter' not in s:
    s = s.replace('from .libero import LiberoRLAdapter\n',
                  'from .libero import LiberoRLAdapter\nfrom .nut_insert import NutInsertRLAdapter\n')
    s = s.replace("__all__ = ['LiberoRLAdapter', 'RoboTwinRLAdapter']",
                  "__all__ = ['LiberoRLAdapter', 'NutInsertRLAdapter', 'RoboTwinRLAdapter']")
    p.write_text(s)

# 2) RL configs
shutil.copyfile(HERE / 'model_pi05_nut_insert.py',
                FV / 'configs/rl/model/pi05_nut_insert.py')
shutil.copyfile(HERE / 'simulator_nut_insert.py',
                FV / 'configs/rl/simulator/nut_insert.py')

# 3) allow env_type nut_insert in the RL front-end validation
p = FV / 'fluxvla/engines/runners/rlinf_train_runner.py'
s = p.read_text()
if "env.env_type == 'nut_insert'" not in s:
    old = """            elif (env.env_type != 'libero'
                  or env.task_suite_name != 'libero_10'):
                raise ValueError('Expected LIBERO-10 or RoboTwin')"""
    new = """            elif env.env_type == 'nut_insert':
                pass
            elif (env.env_type != 'libero'
                  or env.task_suite_name != 'libero_10'):
                raise ValueError(
                    'Expected LIBERO-10, RoboTwin or nut_insert')"""
    assert old in s
    p.write_text(s.replace(old, new))
print('FluxVLA patched')
