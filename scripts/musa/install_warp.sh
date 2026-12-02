#!/usr/bin/env bash
# 在已激活、可访问系统 torch_musa 的独立 venv 中构建 mp_22 物理后端。
set -euo pipefail
build_root=${1:?用法：bash scripts/musa/install_warp.sh 专用构建目录}
export PATH="/usr/local/musa/bin:$PATH"
python -c 'import sys, torch, torch_musa; assert sys.prefix != sys.base_prefix, "请先激活独立虚拟环境"; assert torch.musa.is_available()'
mkdir -p "$build_root"
build_root=$(cd "$build_root" && pwd)
cd "$build_root"
if [[ ! -f .supermimic-warp-build ]]; then
    if [[ -n "$(ls -A)" ]]; then
        echo "请选择空构建目录，或本脚本已创建的目录。" >&2
        exit 1
    fi
    touch .supermimic-warp-build
fi
fetch_file() {
    local name=$1 digest=$2 url=$3
    if [[ -f "$name" ]] && echo "$digest  $name" | sha256sum -c --status; then
        return
    fi
    curl -fL --retry 3 "$url" -o "$name.part"
    echo "$digest  $name.part" | sha256sum -c -
    mv "$name.part" "$name"
}
fetch_source() {
    local repo=$1 revision=$2 digest=$3
    fetch_file "$repo.tar.gz" "$digest" "https://codeload.github.com/MooreThreads/$repo/tar.gz/$revision"
    mkdir -p "$repo"
    tar -xzf "$repo.tar.gz" -C "$repo" --strip-components=1
}
fetch_source warp-musa b8c38aa9311704cecb436a731274842f742f5c8d \
    9922f6c16120e2e5d751117796e119f8107c82cb6edb19eb03508193cdedcea6
fetch_source mujoco_warp_musa f6888062fc059b2e98cc8434b09a34e6fef54e12 \
    fb0869fced7aeacf52599e0b4515b72a9059f885b1a7953a5067e71380384c30
python -m pip install 'mujoco==3.5.0' 'numpy==1.25.0' 'scipy==1.15.3' 'cmake==4.4.3' 'setuptools==79.0.1' 'wheel==0.37.1' 'psutil==7.2.2' 'etils[epath]' absl-py
fetch_file llvm.7z 243464cc1492e5fb2c7fdd6f45e5cf6b57942f9985e449a5598dcdb666ecfb40 \
    'https://d4i3qtqj3r0z5.cloudfront.net/clang%2Bllvm-warp%4018.1.3-linux-x86_64-gcc9.4.7z'
mkdir -p llvm
(cd llvm && cmake -E tar xf ../llvm.7z)
# 固定提交已有可选插件的二进制文件，setup.py 又要求复制一个 CMake 没有生成的同名文件。
# 跳过重复构建插件，只编译本项目使用的 libwarp 和 libwarp-clang。限制编译并发。
sed -i '101,115d;s/str(multiprocessing.cpu_count())/"4"/g' warp-musa/setup.py
# 路径用引号传给上游 setup.py 的 shlex.split。
export CMAKE_ARGS="-DWARP_LLVM_PREBUILT_DIR='$build_root/llvm' -DMUSA_OFFLOAD_ARCH=mp_22 -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
python -m pip install --no-build-isolation --no-deps ./warp-musa ./mujoco_warp_musa
python -c 'import mujoco, mujoco_warp, warp; warp.init(); print(mujoco.__version__, mujoco_warp.__version__, warp.get_device("musa:0"))'
