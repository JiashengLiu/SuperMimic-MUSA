"""在本仓库的 Python 环境中导出 e24 兼容策略，供作者的独立环境评测。"""

import argparse
from pathlib import Path, PosixPath

import torch

from supermimic.deploy.torch_policy import TorchPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"输出已存在，请指定新文件：{args.output}")
    torch.set_num_threads(1)
    # Python 3.13 的 PosixPath 移至 pathlib._local，v1.1 检查点使用旧模块名。
    with torch.serialization.safe_globals([(PosixPath, "pathlib.PosixPath")]):
        model = TorchPolicy(args.checkpoint, "cpu").model
    rng = torch.Generator().manual_seed(42)

    def sample_inputs():
        return torch.randn(1, 930, generator=rng), torch.randn(1, 680, generator=rng)

    with torch.inference_mode():
        actor = torch.jit.trace(model, sample_inputs())
        for _ in range(3):
            inputs = sample_inputs()
            torch.testing.assert_close(actor(*inputs), model(*inputs), rtol=0, atol=0)
        actor.save(str(args.output))
    print(args.output)


if __name__ == "__main__":
    main()
