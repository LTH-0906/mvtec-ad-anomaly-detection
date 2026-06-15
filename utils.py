"""公用工具函数"""

import random
import time
import numpy as np
import torch
import cv2
from pathlib import Path
from contextlib import contextmanager


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def imread_unicode(filepath, flags=cv2.IMREAD_COLOR):
    """读取图像, 支持中文路径"""
    try:
        with open(filepath, "rb") as f:
            data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(data, flags)
        if img is not None and img.size > 0:
            return img
    except Exception:
        pass
    try:
        from PIL import Image
        pil_img = Image.open(filepath)
        if flags == cv2.IMREAD_GRAYSCALE:
            pil_img = pil_img.convert("L")
        else:
            pil_img = pil_img.convert("RGB")
        arr = np.array(pil_img)
        if flags != cv2.IMREAD_GRAYSCALE and arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr
    except Exception as e:
        print(f"  [WARNING] 无法读取: {filepath} — {e}")
        return None


@contextmanager
def timer(name: str = ""):
    """计时上下文管理器"""
    t0 = time.time()
    yield
    elapsed = time.time() - t0
    if name:
        print(f"  [{name}] 耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    else:
        print(f"  耗时: {elapsed:.1f}s")
