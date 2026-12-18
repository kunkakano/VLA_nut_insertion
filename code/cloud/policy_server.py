#!/usr/bin/env python3
"""云端 π0.5 policy server：加载 pi05_base 或 LoRA 合并 checkpoint，通过 TCP 返回动作块。

协议：4 字节大端长度 + pickle
请求:  {'agentview': uint8(224,224,3), 'wrist': uint8(224,224,3),
        'state': float32(8,), 'language': str}
响应:  {'actions': float32(50,7), 'normalized_ok': bool, 'infer_s': float}

用法（云端 fluxvla env，在 /root/FluxVLA 下）：
  python /root/vla_probe/policy_server.py --port 9999 \
      [--ckpt work_dirs/il_baseline/checkpoints/step-XXXXXX-epoch-XXX.pt]
"""
import argparse
import os
import pickle
import socket
import struct
import sys
import time

import numpy as np
import torch

REPO = '/root/FluxVLA'
ITF_DIR = '/root/vla_probe'
sys.path.insert(0, ITF_DIR)
os.chdir(REPO)

import pi05_interface as itf  # noqa: E402


def recv_msg(conn):
    hdr = b''
    while len(hdr) < 4:
        b = conn.recv(4 - len(hdr))
        if not b:
            return None
        hdr += b
    n = struct.unpack('>I', hdr)[0]
    data = b''
    while len(data) < n:
        b = conn.recv(n - len(data))
        if not b:
            return None
        data += b
    return pickle.loads(data)


def send_msg(conn, obj):
    data = pickle.dumps(obj, protocol=4)
    conn.sendall(struct.pack('>I', len(data)) + data)


def load_model(cfg_path, ckpt_path, bf16_base=False, adapter_dir=''):
    from mmengine import Config
    from fluxvla.engines import build_vla_from_cfg

    cfg = Config.fromfile(cfg_path)
    model_cfg = cfg.model.copy()
    model = build_vla_from_cfg(model_cfg)
    if adapter_dir:
        # base pi05_base + LoRA adapter (PEFT) -> merged model（与训练保存路径一致）
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        model.freeze_backbones()
        model.from_pretrained()
        lora_cfg = LoraConfig(
            r=int(cfg.model.lora_rank), lora_alpha=int(cfg.model.lora_alpha),
            lora_dropout=float(cfg.model.lora_dropout),
            target_modules=list(cfg.model.lora_target_modules),
            modules_to_save=list(cfg.model.modules_to_save),
            init_lora_weights='gaussian')
        peft_model = get_peft_model(model, lora_cfg)
        adapter_path = os.path.join(adapter_dir, 'adapter_model.safetensors')
        res = set_peft_model_state_dict(peft_model, load_file(adapter_path))
        print(f'[server] adapter {adapter_path}: missing='
              f'{len(res.missing_keys)} unexpected={len(res.unexpected_keys)}',
              flush=True)
        model = peft_model.merge_and_unload()
    elif ckpt_path:
        print(f'[server] loading merged checkpoint: {ckpt_path}', flush=True)
        ck = torch.load(ckpt_path, map_location='cpu', mmap=True,
                        weights_only=True)
        sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'[server] state_dict: missing={len(missing)} '
              f'unexpected={len(unexpected)}', flush=True)
        if missing[:5]:
            print('  missing:', missing[:5], flush=True)
        if unexpected[:5]:
            print('  unexpected:', unexpected[:5], flush=True)
        del ck, sd
    else:
        model.freeze_backbones()
        model.from_pretrained()
    if bf16_base:
        # 冻结主干用 bf16（省显存、略快），openpi_fp32_flow 需要的动作/时间
        # 投影层保持 fp32（与训练时的 keep_lora_trainable_params_fp32 一致）。
        keep_fp32 = ('action_in_proj', 'action_out_proj',
                     'time_mlp_in', 'time_mlp_out')
        for name, param in model.named_parameters():
            if not any(k in name for k in keep_fp32):
                param.data = param.data.to(torch.bfloat16)
        print('[server] cast non-flow params to bf16', flush=True)
    torch.cuda.empty_cache()
    model = model.eval().cuda()
    stats = cfg.train_dataloader.dataset.dataset_statistics['nut_insert']
    print(f'[server] loaded, gpu mem '
          f'{torch.cuda.memory_allocated() / 1e9:.1f} GB', flush=True)
    return model, {'state': stats['proprio'], 'action': stats['action']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',
                    default='configs/pi05/pi05_paligemma_nut_insert_lora.py')
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--adapter', default='', help='LoRA adapter 目录（与 --ckpt 二选一）')
    ap.add_argument('--tokenizer', default='checkpoints/pi05_base')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--max-len', type=int, default=64)
    ap.add_argument('--noise-seed', type=int, default=None,
                    help='若设置：每次推理前 torch.manual_seed，固定 flow 噪声')
    ap.add_argument('--k-samples', type=int, default=1, help='每个 query 取 K 次 flow 采样并平均')
    ap.add_argument('--noise-scale', type=float, default=1.0, help='初始噪声尺度（0=零噪声）')
    ap.add_argument('--bf16', action='store_true',
                    help='冻结主干转 bf16（流动投影层保持 fp32）')
    args = ap.parse_args()

    from fluxvla.engines import build_tokenizer_from_cfg
    tokenizer = build_tokenizer_from_cfg(dict(
        type='PretrainedTokenizer', model_path=args.tokenizer))
    model, stats = load_model(args.config, args.ckpt, args.bf16, args.adapter)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f'[server] listening on {args.host}:{args.port}', flush=True)

    n_req = 0
    while True:
        conn, addr = srv.accept()
        print(f'[server] client {addr}', flush=True)
        try:
            while True:
                req = recv_msg(conn)
                if req is None:
                    break
                if isinstance(req, dict) and req.get('cmd') == 'quit':
                    send_msg(conn, {'ok': True})
                    raise SystemExit(0)
                if isinstance(req, dict) and req.get('cmd') == 'ping':
                    send_msg(conn, {'ok': True, 'n_req': n_req})
                    continue
                t0 = time.time()
                state = np.asarray(req['state'], dtype=np.float32)
                state_norm = itf.normalize(
                    state, stats['state']['min'], stats['state']['max'])
                prompt = itf.prompt_with_state(str(req['language']),
                                               state_norm)
                lang_tokens, lang_masks = itf.tokenize_prompt(
                    prompt, tokenizer, args.max_len)
                images = itf.images_to_tensor(req['agentview'], req['wrist'],
                                              'cuda', torch.float32)
                states = np.zeros(itf.MODEL_ACTION_DIM, dtype=np.float32)
                states[:len(state_norm)] = state_norm
                states = torch.from_numpy(states[None, :]).cuda()
                img_masks = torch.tensor([[True, True]], dtype=torch.bool)
                k = max(1, int(req.get('k', args.k_samples)))
                noise_scale = float(req.get('noise_scale', args.noise_scale))
                noise_seed = req.get('noise_seed', args.noise_seed)
                if noise_seed is not None:
                    torch.manual_seed(int(noise_seed))
                    torch.cuda.manual_seed_all(int(noise_seed))
                chunks = []
                with torch.no_grad(), torch.autocast(
                        'cuda', dtype=torch.bfloat16):
                    for _ in range(k):
                        noise = torch.randn(
                            1, model.n_action_steps, 32,
                            dtype=torch.float32, device='cuda') * noise_scale
                        chunk_k = model.predict_action(
                            images=images, lang_tokens=lang_tokens.cuda(),
                            states=states, img_masks=img_masks.cuda(),
                            lang_masks=lang_masks.cuda(), noise=noise)
                        chunks.append(chunk_k[0].float())
                chunk = torch.stack(chunks).mean(0).cpu().numpy()
                norm7 = chunk[:, :itf.ACTION_DIM]
                actions = itf.denormalize(
                    norm7, stats['action']['min'], stats['action']['max'])
                actions = np.clip(actions, -1.0, 1.0).astype(np.float32)
                infer_s = time.time() - t0
                if not np.isfinite(actions).all():
                    send_msg(conn, {'error': 'non-finite actions'})
                else:
                    send_msg(conn, {'actions': actions,
                                    'infer_s': infer_s,
                                    'k': k,
                                    'noise_scale': noise_scale})
                n_req += 1
                if n_req <= 3 or n_req % 20 == 0:
                    print(f'[server] req {n_req} infer {infer_s * 1000:.0f} ms',
                          flush=True)
        except (ConnectionError, BrokenPipeError, EOFError) as e:
            print(f'[server] client disconnected: {e}', flush=True)
        finally:
            conn.close()


if __name__ == '__main__':
    main()
