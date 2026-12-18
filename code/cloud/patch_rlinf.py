#!/usr/bin/env python3
"""把 NutAssemblyRound env 装进 RLinf（云端 /root/FluxVLA/src/RLinf）。"""
import shutil
from pathlib import Path

RL = Path('/root/FluxVLA/src/RLinf')
HERE = Path(__file__).resolve().parent

# 1) env module
pkg = RL / 'rlinf/envs/nut_insert'
pkg.mkdir(parents=True, exist_ok=True)
(pkg / '__init__.py').write_text(
    'from .nut_insert_env import NutInsertEnv  # noqa: F401\n')
shutil.copyfile(HERE / 'nut_insert_env.py', pkg / 'nut_insert_env.py')

# 2) enum + factory
p = RL / 'rlinf/envs/__init__.py'
s = p.read_text()
if 'NUT_INSERT' not in s:
    s = s.replace('    POLARIS = "polaris"\n',
                  '    POLARIS = "polaris"\n    NUT_INSERT = "nut_insert"\n')
    anchor = '''    elif env_type == SupportedEnvType.POLARIS:
        from rlinf.envs.polaris.polaris_env import PolarisEnv

        return PolarisEnv
'''
    add = '''    elif env_type == SupportedEnvType.POLARIS:
        from rlinf.envs.polaris.polaris_env import PolarisEnv

        return PolarisEnv
    elif env_type == SupportedEnvType.NUT_INSERT:
        from rlinf.envs.nut_insert.nut_insert_env import NutInsertEnv

        return NutInsertEnv
'''
    assert anchor in s
    s = s.replace(anchor, add)
p.write_text(s)

# 3) Hydra env config
cfg_dir = RL / 'examples/embodiment/config/env'
shutil.copyfile(HERE / 'env_nut_insert.yaml', cfg_dir / 'nut_insert.yaml')
print('RLinf patched')
