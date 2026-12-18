"""Python RL defaults registered with Hydra by RLinfTrainRunner.

NutAssemblyRound (robosuite) stand-in task for the perturbed precise-insertion
project. Values here are sized for a single 24GB GPU (pilot): 2 envs, 320-step
rollout epoch, chunk=10, horizon=50 (matches the SFT checkpoint).
"""
defaults = [
    dict(**{'/env@env.train': 'nut_insert'}),
    dict(**{'/env@env.eval': 'nut_insert'}), '_self_'
]
simulator = dict(
    name='nut_insert',
    placement=dict(**{'actor,env,rollout': 'all'}),
    action_chunk=10,
    action_dim=7,
    action_horizon=50,
    num_steps=10,
    noise_level=0.5,
    tokenizer_path='${oc.env:FLUXVLA_ROOT}/checkpoints/pi05_base',
    norm_stats_path=None,
    rollout_micro_batch_size=None,
    adapter=dict(
        type='NutInsertRLAdapter',
        config_path=('${oc.env:FLUXVLA_ROOT}/configs/pi05/'
                     'pi05_paligemma_nut_insert_lora.py'),
        tokenizer_path='${simulator.tokenizer_path}',
        max_len=64),
    model_overrides=dict())

runner = dict(
    logger=dict(experiment_name='nut_insert_ppo_${actor.model.experiment_tag}'))

env = dict(
    train=dict(
        rollout_epoch=1,
        total_num_envs=2,
        max_episode_steps=320,
        max_steps_per_rollout_epoch=320,
        auto_reset=False,
        ignore_terminations=True,
        reward_coef='${algorithm.reward_coef}',
        perturbation=dict(
            enabled=True,
            prob=0.5,
            kinds=['shift'],
            levels=['light', 'medium', 'heavy'],
            trigger_z=0.95),
        video_cfg=dict(save_video=False)),
    eval=dict(
        rollout_epoch=1,
        total_num_envs=2,
        max_episode_steps=400,
        max_steps_per_rollout_epoch=400,
        auto_reset=True,
        ignore_terminations=True,
        is_eval=True,
        group_size=1,
        video_cfg=dict(
            save_video=False,
            video_base_dir='${runner.logger.log_path}/video/eval')))
