# PJ7 三任务演示

B3 页默认运行抓取入盒，点「L 型拐角示例」可观察清障。ACT-PushT 使用双相机 Vision-ACT v3。泛化推动使用 RoboTwin 2.0 和冻结的 DP3+ / unified_v36。每局可选一到三种不同形状，支持手动摆放和按种子随机放置。

## 直接看结果

两段录像均来自真实仿真。双物块在 19 个规划步内到位，三物块在 95 步内到位。GitHub 页面上的 Download raw file 可把录像保存到电脑播放。[两件录像](../results/web_model_runs/rw-39daf5cdb4f54076af5f24ceeb775607/preview.mp4) · [三件录像](../results/web_model_runs/rw-b50fe9ee87ba4774a47bbc824c315218/preview.mp4)

## 从同学的电脑连接已经运行的 GPU 服务

**Windows 一键启动**适用于已部署这三个模型的 Ubuntu GPU 主机。电脑需要 Node.js 22 或 24 和 OpenSSH 客户端。每次开机后，从云控制台复制当前公网 IP，双击 [启动云端工作台.cmd](../website/启动云端工作台.cmd)，粘贴 IP 并回车。首次默认用户名为 `ubuntu`，也可以输入 `用户名@主机`。连接成功后会记住地址和用户名，下次 IP 相同时直接回车，IP 变了只需粘贴新地址。SSH 提示密码时在窗口里输入。三项服务就绪后网页会自动打开。演示期间保留窗口，按 Ctrl+C 可以断开。云端实例仍按云平台规则计费。

首次连接成功后，在云端终端也可直接执行 `~/pj7-web/start-workbench` 启动模型后台。脚本支持原有的 `~/pj7-web` 部署，以及按下文安装的 `~/robot-final` 仓库。手动连接步骤如下。

电脑安装 Git 和 Node.js 22 或 24。需要一台运行本项目后端的 GPU 主机和获准登录该主机的 SSH 账号。Windows PowerShell 第一个窗口执行下面的命令，将 USER 和 GPU_HOST 替换为自己的登录名和主机地址。如果 GPU 在同一台 Linux 电脑，可以跳过隧道。

```powershell
ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L 127.0.0.1:8018:127.0.0.1:8018 USER@GPU_HOST
```

保持 SSH 窗口开启。第二个 PowerShell 窗口执行：

```powershell
git clone https://github.com/bananagong/robot-final.git
cd robot-final/website
npm.cmd ci
$env:HOST = "127.0.0.1"
$env:PORT = "4181"
$env:ROBOT_BACKEND_URL = "http://127.0.0.1:8018"
$env:ROBOTWIN_BACKEND_URL = "http://127.0.0.1:8018"
node server.mjs
```

用浏览器打开 [本机工作台](http://localhost:4181)。先在 B3 页选红色并点击「运行抓取入盒」，再到 ACT-PushT 页用种子 30200000 运行推块。泛化推动页选择随机放置，取消默认 T 形，依次选择六边形、正方形、梯形，再用种子 30200000 运行。结果和录像由 GPU 主机生成。

### 每次开机后的完整流程

1. 在云平台启动 Ubuntu GPU 实例，复制本次开机的公网 IP。
2. 双击 `website/启动云端工作台.cmd`，粘贴 IP 并回车。窗口提示密码时输入 SSH 密码，输入内容不会回显。
3. 等待窗口出现「工作台已就绪」并自动打开浏览器。这个窗口和云端实例运行期间都要保持开启。
4. 在「B3 抓取」页点击「L 型拐角示例」或自己摆放三个方块，选择目标颜色，点击「运行抓取入盒」。成功标准是目标方块完整进入固定盒、松爪落底并稳定 1 秒。
5. 顶部切到「ACT‑PushT」，使用默认种子 `30200000` 或手动摆放 T 块和目标轮廓，点击「运行推块」。结束后可切换三维视图、停止运行或回放录像。
6. 顶部切到「泛化推动」，选择一至三种不同形状。普通模式可拖动和旋转物块，随机模式输入种子后可复现布局，点击「运行泛化推动」。
7. 结束演示后回到启动窗口按 `Ctrl+C`，再停止云平台 GPU 实例。

如果启动窗口提示服务未就绪，先检查公网 IP 是否是本次开机的新地址，再确认云端实例仍在运行。云端服务重启后，需要重新运行启动器建立新的 SSH 隧道。不要同时打开多个启动器窗口。

## 在自己的 NVIDIA GPU 上建立后端

以下命令在 Ubuntu 22.04 的 Bash 中执行。参考部署使用 RTX 3090、NVIDIA 驱动 550、Miniconda、两套 Python 环境。需要能访问 GitHub Releases、Git LFS、PyTorch 和 PyPI。先确认 nvidia-smi 能看到显卡，系统已安装 NVIDIA EGL 和 Vulkan 驱动。使用 WSL2 时还需验证 SAPIEN 能绑定 NVIDIA Vulkan 设备。Windows 电脑也可以连接独立的 Ubuntu GPU 服务器。

```bash
git clone https://github.com/bananagong/robot-final.git
cd robot-final
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n pj7-mujoco python=3.11 pip
conda activate pj7-mujoco
export PYTHONNOUSERSITE=1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install "setuptools<81" wheel 'numpy==1.26.4' mujoco==3.3.7 robosuite==1.5.2 opencv-python==4.11.0.86 scipy shapely h5py zstandard einops matplotlib ipython imageio imageio-ffmpeg PyOpenGL
python -m pip install --no-build-isolation --no-deps -e .
python scripts/download_artifacts.py --profile main
python pj7/act-pusht/preview_pusht.py --download-only
```

为泛化推动建立独立的 Python 3.10 环境，工作目录仍是仓库根目录。

```bash
conda create -y -n robotwin python=3.10 pip
conda activate robotwin
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "setuptools<81" numpy==1.26.4 sapien==3.0.0b1 mplib==0.2.1 trimesh==4.4.3 open3d==0.18.0 "shapely>=2.1,<2.2" scipy gymnasium transforms3d opencv-python==4.10.0.84 h5py Pillow imageio imageio-ffmpeg pyyaml matplotlib
```

获取发布清单内的几何策略权重。在 Ubuntu 安装 git-lfs 后运行下列命令，下载到独立的目录，再将模型复制到项目。请预留约 4 GB 用于权重下载与副本，另需空间安装 Python 和 GPU 依赖。

```bash
git lfs version
assets="$HOME/pj7-generalized-weights"
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lhy3951886137-star/generalized-pushing-robotwin2.0.git "$assets"
GIT_LFS_SKIP_SMUDGE=1 git -C "$assets" checkout 655aed8d9adf016fad5e9d476fa145c00c836731
git -C "$assets" lfs pull --include="*/完整发布包/policies/G-*/best.pt" --exclude="" origin
release=$(dirname "$(find "$assets" -path '*/完整发布包/manifest.json' -print -quit)")
mkdir -p pj7/generalized/policies
cp -r "$release"/policies/G-* pj7/generalized/policies/
```

发布包附带本次干净桌面运行使用的 RoboTwin 场景源码、配置和 Panda 机械臂资产。在仓库根目录应用一次用于干净桌面的加载补丁，启动服务：

```bash
(cd pj7/robotwin-runtime && patch --forward -p1 < ../../website/backend/robotwin-clean-scene.patch)
bash pj7/serve.sh
```

保留服务窗口。在 GPU 主机第二个终端执行 `curl -s http://127.0.0.1:8018/health | python3 -m json.tool`。等待最外层、pusht 和 robotwin 三处 ready 都为 true，再按上节连接网站。如果网页也在这台 Linux 电脑，进入 website，执行 `npm ci`，再执行 `HOST=127.0.0.1 PORT=4181 ROBOT_BACKEND_URL=http://127.0.0.1:8018 ROBOTWIN_BACKEND_URL=http://127.0.0.1:8018 node server.mjs`。

## 源码与权重来源

- B3 和方向示范使用仓库根目录、third_party/act、experiments 下的两份原始配置以及 website/backend。B3 权重来自根目录 publication/release_manifest.json 指定的发布版本。[ColorLift B3](https://github.com/lhy3951886137-star/colorlift-b3)
- pj7/act-pusht 取自本次部署的源码包，保留模型卡和下载器。[ACT-PushT](https://github.com/lhy3951886137-star/ACT-PushT)
- pj7/generalized 收录实际参与推理的 source、teacher-frozen 及发布清单。原库还提供研究报告和可选的 4A 实验。[泛化推动发布版本](https://github.com/lhy3951886137-star/generalized-pushing-robotwin2.0/tree/655aed8d9adf016fad5e9d476fa145c00c836731)
- pj7/robotwin-runtime 是工作台使用的桌面场景子集。RoboTwin 源码提交为 ea8b21121ebb3cd201ff5b3fe361944ac94eda3f，Panda 来自官方 embodiments.zip。[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) · [官方资产](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)
