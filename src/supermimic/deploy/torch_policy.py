"""在 CPU 或 MUSA 上运行训练检查点，接口与 DeployCore 使用的 ONNX 策略一致。"""

from pathlib import Path, PosixPath

import numpy as np
import torch

from supermimic.policy.nets import Policy, PolicyCfg


class TorchPolicy:
    def __init__(self, checkpoint: Path, device: str):
        if device.split(":")[0] == "musa":
            import torch_musa  # noqa: F401  # 注册 PyTorch MUSA 后端

            if not torch.musa.is_available():
                raise RuntimeError("找不到可用的 MUSA 设备，请检查驱动与 torch_musa。")

        # 上游配置把训练目录保存在 PosixPath 中。仅将策略权重送入加速卡。
        with torch.serialization.safe_globals([PosixPath]):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = Policy(PolicyCfg(**ckpt["config"]["policy"]))
        self.model.load_state_dict(ckpt["policy"])
        self.model.to(device).eval()
        self.device = next(self.model.parameters()).device

    @torch.inference_mode()
    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        goal_t = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
        action = self.model(obs_t.unsqueeze(0), goal_t.unsqueeze(0))
        return action[0].cpu().numpy().astype(np.float64)
