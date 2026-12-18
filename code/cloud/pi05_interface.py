#!/usr/bin/env python3
"""第二部分交付：π0.5（pi05_base）观测→模型接口 + 前向自检。

在云端 FluxVLA 环境运行（示例）：
  conda activate fluxvla
  cd /root/FluxVLA
  python /root/vla_probe/pi05_interface.py \
      --stats /root/vla_probe/norm_stats.json \
      --sample /root/vla_probe/sample_obs.npz

接口约定（与 01/02 文档一致）：
  相机: agentview(第三人称) + wrist(手眼)，224x224 RGB
  状态: 8 维 = 7 关节角(rad) + 夹爪宽度(m)
  动作: 7 维 = OSC_POSE [dx,dy,dz,dax,day,daz,grip]（第 3/4 维恒 0）
  语言: "insert the nut onto the peg"

预处理对齐 FluxVLA π0.5-base 配方（configs/pi05/pi05_paligemma_ur3_full_finetune.py）：
  1) 状态 min-max 归一化到 [-1,1]（契约 ⑤ 固定统计量）→ 32 维零填充
  2) 状态离散化进 prompt：Task: ..., State: <256-bin ints>;\nAction:
  3) 图像 [0,1]→[-1,1]，两相机通道拼接成 [B, 6, 224, 224]
  4) tokenizer 用 pi05_base 自带文件（PretrainedTokenizer）
  5) 动作先用 min-max 归一化（训练侧同款），推理输出取前 7 维反归一化
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ---------------- 任务常量 ----------------
LANGUAGE = "insert the nut onto the peg"
CAMERA_KEYS = ("observation.images.agentview", "observation.images.wrist")
STATE_DIM = 8
ACTION_DIM = 7
MODEL_ACTION_DIM = 32
MAX_PROMPT_LEN = 64
IMG_SIZE = 224
# PreparePromptWithState: 256 bins over [-1, 1]
STATE_BINS = np.linspace(-1, 1, 256 + 1)[:-1]


# ---------------- 统计量 / 归一化 ----------------
def load_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    stats = {}
    for key in ("state", "action"):
        stats[key] = {k: np.asarray(d[key][k], dtype=np.float32)
                      for k in ("mean", "std", "min", "max")}
    return stats


def normalize(x, low, high):
    """min-max 到 [-1,1]（契约 ⑤ 的 min/max）；常量维直接置 0。

    和 FluxVLA NormalizeStatesAndActions(norm_type='min_max',
    zero_constant_min_max_dims=True) 一致。
    """
    x = np.asarray(x, dtype=np.float32)
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    span = high - low
    safe = np.where(span != 0, span + 1e-6, 1.0)
    return np.where(span != 0, (x - low) / safe * 2.0 - 1.0, 0.0)


def denormalize(x, low, high):
    """min-max 反归一化；常量维（动作 3/4 维）回到 0。"""
    x = np.asarray(x, dtype=np.float32)
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    span = high - low
    return 0.5 * (x + 1.0) * span + low


# ---------------- prompt / 图像 ----------------
def prompt_with_state(task, state_norm):
    """与 FluxVLA PreparePromptWithState 完全一致（OpenPI π0.5 格式）。"""
    disc = np.digitize(state_norm, bins=STATE_BINS) - 1
    cleaned = str(task).strip().replace("_", " ").replace("\n", " ")
    state_str = " ".join(map(str, disc.tolist()))
    return f"Task: {cleaned}, State: {state_str};\nAction: "


def images_to_tensor(agentview, wrist, device, dtype):
    """两路 uint8 HWC → [1, 6, 224, 224]，[-1, 1]（SimpleNormalizeImages）。"""
    import torchvision.transforms.functional as TF
    from PIL import Image

    chw = []
    for img in (agentview, wrist):
        arr = np.asarray(img)
        if arr.shape[:2] != (IMG_SIZE, IMG_SIZE):
            arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).resize(
                (IMG_SIZE, IMG_SIZE), Image.BILINEAR))
        x = arr.astype(np.float32) / 255.0 * 2.0 - 1.0
        chw.append(np.asarray(torch.from_numpy(x).permute(2, 0, 1)))
    images = torch.from_numpy(np.stack(chw).reshape(1, -1, IMG_SIZE, IMG_SIZE))
    return images.to(device=device, dtype=dtype)


def tokenize_prompt(prompt, tokenizer, max_len=MAX_PROMPT_LEN):
    ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    mask = [True] * len(ids)
    if len(ids) < max_len:
        pad = max_len - len(ids)
        ids = ids + [0] * pad
        mask = mask + [False] * pad
    else:
        ids, mask = ids[:max_len], mask[:max_len]
    return (torch.tensor([ids], dtype=torch.long),
            torch.tensor([mask], dtype=torch.bool))


# ---------------- 模型加载 / 前向 ----------------
def build_model(repo, config_rel, ckpt_rel, device="cuda", dtype=None):
    import torch
    from mmengine import Config
    from fluxvla.engines import build_vla_from_cfg

    cfg = Config.fromfile(os.path.join(repo, config_rel))
    model_cfg = cfg.model.copy()
    model_cfg.pretrained_name_or_path = ckpt_rel
    t0 = time.time()
    model = build_vla_from_cfg(model_cfg)
    model.freeze_backbones()
    model.from_pretrained()          # 从 ./checkpoints/pi05_base/model.safetensors
    print(f"[load] pretrained weights loaded in {time.time() - t0:.1f}s")
    model = model.eval()
    if dtype is None:
        model = model.to(device=device)   # keep fp32 params (openpi_fp32_flow)
    else:
        model = model.to(device=device, dtype=dtype)
    return model


def predict_chunk(model, images, states, lang_tokens, lang_masks, img_masks,
                  seed=0):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        chunk = model.predict_action(
            images=images,
            lang_tokens=lang_tokens.to(images.device),
            states=states.to(images.device),
            img_masks=img_masks.to(images.device),
            lang_masks=lang_masks.to(images.device),
        )
    return chunk


def build_inputs(sample, stats, tokenizer, device, dtype):
    """从一条本任务观测（sample_obs.npz）构造模型输入。"""
    state = np.asarray(sample["state_t0"], dtype=np.float32)
    state_norm = normalize(state, stats["state"]["min"], stats["state"]["max"])
    prompt = prompt_with_state(str(sample["language"]), state_norm)
    lang_tokens, lang_masks = tokenize_prompt(prompt, tokenizer)
    images = images_to_tensor(sample["agentview_t0"], sample["wrist_t0"],
                              device=device, dtype=dtype)
    # 先做 prompt（原生 8 维），再补零到 32
    states_pad = np.zeros(MODEL_ACTION_DIM, dtype=np.float32)
    states_pad[:len(state_norm)] = state_norm
    states = torch.from_numpy(states_pad[None, :]).to(device=device)
    img_masks = torch.tensor([[True, True]], dtype=torch.bool)
    return dict(images=images, states=states, lang_tokens=lang_tokens,
                lang_masks=lang_masks, img_masks=img_masks), prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/root/FluxVLA")
    ap.add_argument("--config", default="configs/pi05/pi05_paligemma_ur3_full_finetune.py")
    ap.add_argument("--ckpt", default="checkpoints/pi05_base/model.safetensors")
    ap.add_argument("--tokenizer", default="checkpoints/pi05_base")
    ap.add_argument("--stats", default="norm_stats.json")
    ap.add_argument("--sample", default="sample_obs.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    print("torch", torch.__version__, "cuda", torch.version.cuda,
          "available", torch.cuda.is_available())
    print("gpu:", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    stats = load_stats(args.stats)
    sample = np.load(args.sample)
    print("sample keys:", sorted(sample.files))
    print("state_t0:", np.asarray(sample["state_t0"]))
    print("language:", str(sample["language"]))

    from fluxvla.engines import build_tokenizer_from_cfg
    tokenizer = build_tokenizer_from_cfg(dict(
        type="PretrainedTokenizer", model_path=args.tokenizer))
    inputs, prompt = build_inputs(sample, stats, tokenizer, "cuda",
                                  torch.float32)
    print("prompt:", repr(prompt[:160]), f"... ({len(prompt)} chars)")
    print("lang_tokens:", tuple(inputs["lang_tokens"].shape),
          "valid tokens:", int(inputs["lang_masks"].sum()))
    print("images:", tuple(inputs["images"].shape),
          "states:", tuple(inputs["states"].shape),
          "img_masks:", tuple(inputs["img_masks"].shape))

    model = build_model(args.repo, args.config, args.ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e9:.2f}B")
    torch.cuda.synchronize()
    print("gpu mem after load (GB):",
          round(torch.cuda.memory_allocated() / 1e9, 2))

    t0 = time.time()
    chunk = predict_chunk(model, **inputs, seed=args.seed)
    torch.cuda.synchronize()
    print(f"forward time: {time.time() - t0:.2f}s")
    print("action chunk:", tuple(chunk.shape), chunk.dtype)

    chunk_np = chunk[0].detach().float().cpu().numpy()
    assert chunk_np.shape[-1] >= ACTION_DIM
    assert np.isfinite(chunk_np).all(), "action chunk has NaN/Inf"
    norm7 = chunk_np[:, :ACTION_DIM]
    denorm7 = denormalize(
        norm7, stats["action"]["min"], stats["action"]["max"])
    np.set_printoptions(precision=4, suppress=True, linewidth=160)
    print("normalized chunk (first 7 dims, first 3 steps):\n",
          norm7[:3])
    print("normalized chunk range: min", float(norm7.min()),
          "max", float(norm7.max()))
    print("denormalized chunk (first 7 dims, first 3 steps):\n",
          denorm7[:3])
    print("denormalized range: min", float(denorm7.min()),
          "max", float(denorm7.max()))
    print("gpu mem allocated (GB):",
          round(torch.cuda.max_memory_allocated() / 1e9, 2))

    if args.out:
        np.savez(args.out, normalized=chunk_np,
                 denormalized=denorm7, prompt=prompt)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
