import os
import platform

def get_device_info() -> tuple[str, str]:
    # 检查是否有可用的CUDA设备
    if platform.system() == "Linux" and os.path.exists("/dev/nvidia0"):
        return "cuda:0", "NVIDIA GPU"
    # 检查是否有可用的ROCm设备（AMD GPU）
    elif platform.system() == "Linux" and os.path.exists("/dev/kfd"):
        return "cuda:0", "AMD GPU"
    return "cpu", "CPU"


def get_device() -> str:
    # 检查是否有可用的CUDA设备
    if platform.system() == "Linux" and (os.path.exists("/dev/nvidia0") or os.path.exists("/dev/kfd")):
        return "cuda:0"
    return "cpu" 