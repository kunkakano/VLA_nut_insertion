#!/usr/bin/env python3
import os, sys
os.chdir('/root/FluxVLA'); sys.path.insert(0, '/root/FluxVLA')
from fluxvla.engines.runners.rlinf_train_runner import RLinfTrainRunner
root = RLinfTrainRunner.prepare_environment()
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
with initialize_config_dir(config_dir=str(root / 'configs/rl'), version_base='1.3'):
    cfg = compose(config_name='default', overrides=[
        'model=pi05_nut_insert', 'simulator=nut_insert',
        'actor.model.model_path=work_dirs/il_baseline/checkpoints/latest-checkpoint.pt'])
RLinfTrainRunner.validate_frontend_cfg(cfg)
print('validate_frontend_cfg OK; env_type:', cfg.env.train.env_type,
      'action_horizon:', cfg.actor.model.fluxvla.action_horizon,
      'adapter:', cfg.actor.model.fluxvla.observation_adapter.type)
