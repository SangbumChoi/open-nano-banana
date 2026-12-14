"""Current compact profile; environment overrides keep benchmark profiles explicit."""
import os
import platform

QWEN_VL_ID = os.getenv('VLM_MODEL_ID', 'Qwen/Qwen3.5-4B')
SAM3_ID = 'facebook/sam3'
DEPTH_ID = 'depth-anything/DA3-SMALL'
MLX_MODEL_ID = os.getenv('MLX_MODEL_ID', 'mlx-community/Qwen3.5-4B-4bit')


def vlm_backend():
    requested = os.getenv('VLM_BACKEND', 'auto')
    if requested not in ('auto', 'mlx', 'transformers'):
        raise ValueError('VLM_BACKEND must be auto, mlx or transformers')
    if requested != 'auto':
        return requested
    if platform.system() == 'Darwin' and platform.machine() == 'arm64' and QWEN_VL_ID == 'Qwen/Qwen3.5-4B':
        return 'mlx'
    return 'transformers'


def runtime_device():
    import torch
    requested = os.getenv('MODEL_DEVICE', 'auto')
    if requested != 'auto':
        if requested not in ('cpu', 'mps', 'cuda'):
            raise ValueError('MODEL_DEVICE must be auto, cpu, mps or cuda')
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'
