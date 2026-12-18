"""FluxVLA RL observation adapter for the NutAssemblyRound task.

Registered as PROCESSORS entry `NutInsertRLAdapter`; used by
fluxvla.models.vlas.pi05_rl_builder (simulator.adapter).
"""

import json

import numpy as np
import torch

from fluxvla.engines import PROCESSORS, build_tokenizer_from_cfg
from fluxvla.engines.utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)

LANGUAGE = 'insert the nut onto the peg'
STATE_DIM = 8
MODEL_STATE_DIM = 32
ACTION_DIM = 7
IMAGE_SIZE = 224


@PROCESSORS.register_module()
class NutInsertRLAdapter:
    """Raw env obs -> π0.5 inputs; model actions -> denormalized env actions."""

    def __init__(self,
                 config_path: str,
                 tokenizer_path: str,
                 norm_stats_path: str = None,
                 stats_key: str = 'nut_insert',
                 max_len: int = 64):
        from mmengine import Config
        cfg = Config.fromfile(config_path)
        stats = None
        if norm_stats_path:
            with open(norm_stats_path, encoding='utf-8') as f:
                stats = json.load(f)
        if stats is None:
            stats = cfg.train_dataloader.dataset.dataset_statistics
        if stats_key not in stats:
            raise KeyError(f'Missing stats key {stats_key!r}')
        entry = stats[stats_key]
        self.state_stats = {
            k: np.asarray(entry['proprio'][k], dtype=np.float32)
            for k in ('mean', 'std', 'min', 'max')
        }
        self.action_stats = {
            k: np.asarray(entry['action'][k], dtype=np.float32)
            for k in ('mean', 'std', 'min', 'max')
        }
        self.max_len = int(max_len)
        self.tokenizer = build_tokenizer_from_cfg(dict(
            type='PretrainedTokenizer', model_path=tokenizer_path))
        self.bins = np.linspace(-1, 1, 256 + 1)[:-1]

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _norm_minmax(x, stats):
        x = np.asarray(x, dtype=np.float32)
        low, high = stats['min'], stats['max']
        span = high - low
        safe = np.where(span != 0, span + 1e-6, 1.0)
        return np.where(span != 0, (x - low) / safe * 2.0 - 1.0, 0.0)

    def _prompt(self, language, state_norm):
        disc = np.digitize(state_norm, bins=self.bins) - 1
        text = str(language).strip().replace('_', ' ').replace('\n', ' ')
        state_str = ' '.join(map(str, disc.tolist()))
        return f'Task: {text}, State: {state_str};\nAction: '

    def _tokenize(self, prompt):
        ids = list(self.tokenizer(prompt, add_special_tokens=True)['input_ids'])
        mask = [True] * len(ids)
        if len(ids) < self.max_len:
            pad = self.max_len - len(ids)
            ids = ids + [0] * pad
            mask = mask + [False] * pad
        else:
            ids, mask = ids[:self.max_len], mask[:self.max_len]
        return ids, mask

    @staticmethod
    def _image_tensor(image):
        # image: uint8 HWC (already flipped by the env) -> float [-1,1] CHW
        x = np.asarray(image, dtype=np.float32) / 255.0 * 2.0 - 1.0
        return torch.from_numpy(x).permute(2, 0, 1)

    # ---------------------------------------------------------------- call
    def __call__(self, env_obs):
        states = self._numpy(env_obs['states'])
        main = self._numpy(env_obs['main_images'])
        wrist = self._numpy(env_obs['wrist_images'])
        prompts = env_obs.get('task_descriptions')
        batch = states.shape[0]
        if prompts is None:
            prompts = [LANGUAGE] * batch
        rows_images, rows_tokens, rows_masks, rows_states = [], [], [], []
        for i in range(batch):
            z = self._norm_minmax(states[i], self.state_stats)
            prompt = self._prompt(prompts[i], z)
            ids, mask = self._tokenize(prompt)
            rows_tokens.append(ids)
            rows_masks.append(mask)
            img = torch.cat([self._image_tensor(main[i]),
                             self._image_tensor(wrist[i])], dim=0)
            rows_images.append(img)
            padded = np.zeros(MODEL_STATE_DIM, dtype=np.float32)
            padded[:STATE_DIM] = z
            rows_states.append(padded)
        return {
            'images': torch.stack(rows_images),
            'img_masks': torch.ones((batch, 2), dtype=torch.bool),
            'lang_tokens': torch.tensor(rows_tokens, dtype=torch.long),
            'lang_masks': torch.tensor(rows_masks, dtype=torch.bool),
            'states': torch.from_numpy(np.stack(rows_states)),
        }

    # --------------------------------------------------------- env actions
    def env_actions(self, model_actions, action_chunk, action_dim, *,
                    env_obs=None):
        raw = self._numpy(model_actions[:, :action_chunk, :action_dim])
        low = self.action_stats['min'][:action_dim]
        high = self.action_stats['max'][:action_dim]
        span = high - low
        actions = 0.5 * (raw + 1.0) * span + low
        actions = np.clip(actions, -1.0, 1.0).astype(np.float32)
        if not np.isfinite(actions).all():
            raise ValueError('Non-finite NutAssemblyRound env action')
        return torch.from_numpy(actions)
