"""从上游 v1.1 发布包提取示例所需文件，逐个验证 SHA-256。"""

import argparse
import hashlib
import os
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen


RELEASE = (
    "https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/"
    "releases/download/v1.1/e24_0355000_lean35kfs.tar.gz"
)
XML_URL = (
    "https://raw.githubusercontent.com/mujocolab/mjlab/"
    "8bb2bc9e187797689ec82c78c35019afd2fd0376/src/mjlab/asset_zoo/"
    "robots/unitree_g1/xmls/g1.xml"
)
XML_SHA = "febdcbeffbbf84051556ae41a5ac1b43fb479a5d76bdb3f54824dbc2721c20aa"
CLIP = "shanshen_duosuomao_lean35kfs_pad2.npz"
FILES = {
    "deploy_artifacts/ckpts/e24_0355000.pt": "657222939a463a0e7889ee9130cc17a4962640f038a13724fbe6322fced4824d",
    "deploy_artifacts/e24_0355000/deploy_config.json": "081c789e95c40e30554b0164a3253c0672c568462fc0041d8407c7f54c6ffe38",
    "deploy_artifacts/e24_0355000/policy.onnx": "479faa5d196a53be6575b9abb59740349decfa3643f386f4ad845650e74b04ed",
    "data/real_reset/lean35kfs_landing_real_e22e23.npz": "747ea8fd4daa022f7834afdeeef22ce025a0a4e87fc3e3af7ba5936e985c149a",
    f"deploy_artifacts/clips/{CLIP}": "bdf3f73396fa53b85632d882313f843d5a4cdea73765dcd0ae246a50e96455d1",
    f"data/npz/lean35kfs_only/{CLIP}": "a00ee679490e680d1dc40df48cf3fb53db07bc929c8568dc79b2de5eef6ed135",
}


def stream_digest(stream, output=None):
    digest = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        digest.update(block)
        if output is not None:
            output.write(block)
    return digest.hexdigest()


def verified(path, expected):
    if not path.exists():
        return False
    with path.open("rb") as stream:
        if stream_digest(stream) != expected:
            raise ValueError(f"本地已有同名文件，校验不符：{path}")
    return True


def save(stream, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            if stream_digest(stream, out) != expected:
                raise ValueError(f"下载内容校验失败：{path}")
            out.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"SHA-256 OK  {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="仓库根目录")
    parser.add_argument("--archive", type=Path, help="已下载的上游 v1.1 tar.gz")
    args = parser.parse_args()
    xml = args.root / "data/mjlab/g1.xml"
    if not verified(xml, XML_SHA):
        with urlopen(XML_URL, timeout=90) as stream:
            save(stream, xml, XML_SHA)
    pending = {p for p, sha in FILES.items() if not verified(args.root / p, sha)}
    if pending:
        source = args.archive.open("rb") if args.archive else urlopen(RELEASE, timeout=90)
        with source, tarfile.open(fileobj=source, mode="r|gz") as archive:
            for member in archive:
                if member.name in pending and member.isfile():
                    with archive.extractfile(member) as stream:
                        save(stream, args.root / member.name, FILES[member.name])
                    pending.remove(member.name)
                    if not pending:
                        break
        if pending:
            raise ValueError(f"发布包缺少文件：{sorted(pending)}")
    print("示例所需的 7 个文件校验通过。")


if __name__ == "__main__":
    main()
