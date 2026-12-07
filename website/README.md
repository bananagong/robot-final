# ColorLift Studio

顶部可切换「B3 抓取」「ACT‑PushT」「泛化推动」。B3 是抓取项目的实验编号。发布的 B3a 权重在训练时加入了目标方块相对位置的辅助预测任务。抓取页面运行方向示范控制器。

## 启动

Windows 双击 `启动模型网站.cmd` 并打开 http://localhost:4180 。单独启动 Node 网站时，可以在 http://localhost:4173 编辑场景和查看记录。

也可在此目录执行：

```powershell
npm.cmd install
npm.cmd start
```

运行 `npm.cmd test` 检查几何碰撞、场景验证及 robosuite 布局映射。运行时不依赖 CDN、在线字体或外部素材。Three.js 从本地依赖提供。

## 使用

### RoboTwin 2.0 泛化推动

打开 `/robotwin.html`，点击卡片添加或移除物块。最多三件，每种一件。训练形状是 T 形、L 形、十字形、长方形、正方形、三角形和五边形。梯形、六边形和非对称形来自发布包的留出测试集。

普通模式支持拖动实心物块和同编号的虚线目标，并分别调整朝向。随机模式保留所选形状，更换种子可重新摆放。两种模式都把屏幕上的逐件坐标、角度和目标直接提交给仿真。单物体调用发布包的 DP3+ student，多物体使用 unified_v36 几何版规划顺序。运行时显示全桌相机和逐件得分。按发布包规则，每件的覆盖率至少 90%，且高度与 0.755 m 的差小于 0.01 m。多物体按结束时全部到位判定。

只编辑场景，双击 `启动网站.cmd` 即可。真实运行需要具备 NVIDIA Vulkan 渲染能力的 Linux 环境、RoboTwin 2.0 的 Panda 资产和 v36 完整发布包。上游 RoboTwin 官方文档列明 WSL 不支持渲染和 GPU 仿真，因此本机 WSL 中安装的环境可检查依赖，不能作为真实运行环境。请在原生 Linux 或具备 Vulkan 的 Linux GPU 实例安装模型环境，再通过远程后端连接网站。务必确保模型 Python 能使用 OpenCV。Windows 启动脚本默认查找以下 WSL 安装目录，也可用环境变量覆盖。

```powershell
$env:ROBOTWIN_PYTHON = "/实际路径/RoboTwin环境/bin/python"
$env:ROBOTWIN_ROOT = "/实际路径/RoboTwin"
$env:ROBOTWIN_RELEASE = "/实际路径/完整发布包"
node ./scripts/start-model.mjs
```

服务启动时校验 12 组权重的 SHA256 并尝试读取 SAPIEN 渲染帧。编辑器会显示缺少的配置或环境检查错误。已有模型服务运行时，先关闭其启动窗口再应用新配置。三个任务通过同一模型服务排队互斥，同一时刻只有一局使用运行槽。

运行目录 `results/web_model_runs/<run_id>/` 保存网页提交的 `request.json`、仿真初始物体变换 `initial_state.json`、原生 `trial.json`、网站结果 `result.json` 和有画面时的 `preview.mp4`。在已有原生环境中，可以用同一个请求文件核对终端和网页结果。请将输出指向新的目录。

```bash
"$ROBOTWIN_PYTHON" backend/robotwin_worker.py --release "$ROBOTWIN_RELEASE" \
  --robotwin "$ROBOTWIN_ROOT" --probe
"$ROBOTWIN_PYTHON" backend/robotwin_worker.py --release "$ROBOTWIN_RELEASE" \
  --robotwin "$ROBOTWIN_ROOT" --request /path/to/request.json --output /tmp/robotwin-comparison \
  > /tmp/robotwin-comparison.log
```

上游代码、模型和安装记录见 [泛化推动发布仓库](https://github.com/lhy3951886137-star/generalized-pushing-robotwin2.0)。

### B3 抓取

1. 默认提供三个方块的示例布局，可点击“清空”重新摆放。
2. 点击右上角某种颜色的方块，把鼠标移动到二维桌面，左键固定中心。每种颜色一个，与现有三方块策略匹配。
3. 单击已放置方块可选中；拖动移动；沿灰色弧线或圆形旋转柄拖动可旋转。属性面板也可输入 X/Y（mm）和调整角度。
4. 旋转后的真实轮廓进行多边形相交检测。交叠部分红色斜线+禁止图标；无效新方块不能放置；无效移动/旋转在松开时恢复。
5. 方块中心限制在 X/Y ±145 mm，方块边长40 mm。虚线框表示中心位置支持范围，方块外缘可越出虚线框；实际桌面0.8 m，不会越出桌面。此为编辑合法性限制，不保证所有场景都适合现有策略。
6. 选择抓取目标后点击「运行方向示范」。页面显示前方相机画面和抓取阶段。模型服务离线或缺少方向示范时，按钮禁用并显示原因。
7. 三维画面拖动旋转、滚轮缩放、右键平移；可选透视/正面/俯视。
8. 导出和导入场景 JSON，可重复比较模型表现；三方块完整布局会自动本地保存。
9. Esc取消摆放，Delete/Backspace删除选中方块，Ctrl/⌘+Z撤销。

## 运行记录

每次点击运行会生成记录，保存初始布局、目标颜色、演示/模型来源、阶段切换步数、执行步数、接收状态中的最大抬升与最长保持、实际经过时间和最终结果。页面下方或左侧“记录”可查看，支持筛选来源、查看详情、恢复初始布局、导出单次或全部JSON。

记录保存在当前浏览器localStorage，最多保留最近30次；清理浏览器数据会移除，重要记录请导出。存储不可用时会显示提示，并暂存在当前页面。刷新时未终止的记录标记“页面中断”，不能据此断定后端任务是否停止。记录不包含视频或模型权重。

模型成功率只计算后端明确判为成功或失败、且正常完成/失败的模型任务；演示完成、手动停止、页面中断、连接错误和未判分任务单独保留。完成步数及平均完成步数仅统计模型明确成功回合。此统计范围仅为浏览器保留的30条记录，不能替代固定测试集完整评测。演示动画的高度、保持和步数均不代表真实模型性能。

## 与真实环境的关系

- 坐标沿用 robosuite 世界坐标，以桌面中心为X/Y原点，单位米，yaw弧度；渲染器转换为 Three.js 的Y向上坐标。
- 桌面高度0.8 m、方块尺寸0.04 m、现有成功判据“相对初始高度抬升超过4 cm并稳定保持2秒”。
- 当前三维机械臂是程序绘制的 Panda 风格预览，并非 robosuite 实时仿真、官方精确机器人网格或训练策略输出。演示采用插值轨迹，没有物理接触求解。
- 真实环境还会检查接触、速度、漂移、抓错颜色等条件；网页不自行替代后端判分。
- 任意手工布局可能超出模型训练分布。编辑器只验证中心范围和方块重叠，没有沿用训练数据的近邻距离、保留区域、IK/可见性筛选。模型后端应明确验证可执行性并返回错误，不应静默移动物体。

## 接模型

本机服务 `backend/robot_service.py` 复用 Ubuntu 项目 `/home/banus/colorlift-b3` 的冻结 seed44 权重。网页固定提交 `controller: "direction"`。冻结 B3 策略仍可通过后端接口或原命令行运行。

要求 WSL发行版Ubuntu-22.04、已安装的项目虚拟环境 `.venv/bin/python`、现有模型与NVIDIA CUDA/EGL。启动时验证发布清单中的权重SHA256。模型服务仅监听本机8000，网站仅监听本机4180；没有公网部署或模型上传。

模型服务在同一线程处理 CUDA、EGL 和仿真，同一时间运行一局。冻结 B3 策略使用双相机 128×128 输入、原归一化、颜色 embedding、4/2/1/4 查询节奏和原 EventExecutor。方向示范根据仿真中的物块位置选择夹爪朝向，先在高处旋转，再下降抓取。方向示范允许方块边缘相接，后端会拒绝几何重叠并验证初始布局的静置稳定性。网页将新回合标为「方向示范」，旧 B3 和演示记录仍可打开和导出。

停止按钮会等待仿真退出并收到最终取消事件，取消不计成功/失败。模型服务异常、通信错误也不伪报抓取失败。结果来自原环境稳定接触、速度、漂移、连续2秒和正确目标判据。contact-qualified为额外诊断，独立于任务成功率。

每项运行保存至 `机器人项目/results/web_model_runs/<run_id>/`：`request.json`（输入布局、权重/代码摘要）、`initial_state.json`、`initial_front.png`、`frames.jsonl`（不含图像base64）、`steps.csv`、`front.mp4`和`result.json`。在网页记录详情可回看视频。在线视频链接只在模型服务保留该运行时可用；硬盘文件不会因服务重启删除。

当前接的是已下载的B3发布权重。以后换你们的新模型时，需要对应架构、输入和动作执行配置。协议见 `API.md`。也可手动连接另一个后端：

```powershell
$env:ROBOT_BACKEND_URL = 'http://127.0.0.1:8000'
npm.cmd start
```

后端应在 Python/WSL 中加载模型、按用户布局 reset robosuite、执行策略，并通过 SSE 返回状态和相机图像。将 RGB 编码为 JPEG data URL 放在 `frame.image`，即可直接在网站中显示真正的仿真运行画面。网站已具备该展示路径。

## ACT-PushT

启动模型网站后，从顶部切换到「ACT-PushT」。默认种子为 `30200000`。可以随机生成布局，也可拖动 T 块、调整其角度并移动目标轮廓。目标保持 0°，手动坐标范围沿用发布模型的随机布置范围。

后端使用 ACT-PushT 发布仓库的 `full-vision` 冻结权重。默认源码目录为 `/home/banus/ACT-PushT-review/source/ACT-推T`。其他目录可在启动网站前通过 `PUSH_T_REPO` 指定 WSL 路径。需要现有 WSL Python 环境提供 Shapely、zstandard 和 imageio-ffmpeg。

在 WSL 中将发布资产 `full_random_vision_act_v3--best.pt` 保存为 ACT-PushT 源码内的 `act_v2/runs/full_random_vision_act_v3/best.pt`。也可使用已放在本机该目录的 `preview_pusht.py --download-only`。服务在首局开始时校验 SHA256 并加载权重，两个模型共享一个仿真工作线程。

点击「运行推块」后，摆放区切换为大幅俯视画面，旁边显示布局摘要、覆盖率、倾角、步数和停止按钮。顶部可切换「俯视」和「三维」。结束或停止后保留最后画面和结果，点击「编辑场景」返回之前的布局。成功条件为最高覆盖率至少 95%，全程最大倾角小于 0.2 rad。双相机仍用于模型输入、实时推送及录像。每局的布局、结果与录像保存在 `results/web_model_runs/<run_id>/`，可从页面最近 30 局记录中回看。

## 泛化推动 · RoboTwin 2.0

打开顶部「泛化推动」，从七种训练形状和三种未见形状中任选一至三种，每种最多一件。「普通」可拖动、旋转物块和目标。「随机放置」可按种子复现布局。运行时显示 SAPIEN 全桌相机、各物块覆盖率和规划步数。可停止运行，也可从记录回放已生成的录像。

本次 RTX 3090 部署使用单臂 Panda 和干净桌面。按需安装时，可在 RoboTwin 根目录用 `git apply /path/to/robotwin-clean-scene.patch` 应用网站 `backend` 目录中的兼容补丁；它将双臂 CuRobo 规划器和随机杂物索引延迟到相应功能使用时加载。网页推理沿用发布包的冻结策略和判分。

云端部署时，将 `backend/{robot_service,pusht,robotwin_bridge,robotwin_worker}.py` 放在同一目录。安装发布包所需的 RoboTwin 2.0 环境、Panda 资产和清单内的策略权重。在云端设置 `ROBOTWIN_PYTHON`（推理环境的 Python）、`ROBOTWIN_ROOT`（含 envs、env_cfg 和 assets 的目录）和 `ROBOTWIN_RELEASE`（含 manifest.json 的完整发布包目录），再从网站目录启动：

```bash
"$ROBOTWIN_PYTHON" backend/robot_service.py --robotwin-only --port 8017 --output "$HOME/pj7-web/runs"
```

在本机将 SSH 隧道指向云端回环端口：

```powershell
ssh -N -L 127.0.0.1:8017:127.0.0.1:8017 ubuntu@<云服务器地址>
```

默认端口的隧道连通后，双击「启动模型网站.cmd」即可自动识别云端服务。也可以在网站目录另开 PowerShell 窗口显式指定连接：

```powershell
$env:ROBOTWIN_BACKEND_URL = 'http://127.0.0.1:8017'
.\启动模型网站.cmd
```

B3 和 ACT-PushT 使用本机 WSL。泛化推动使用云端 GPU，回合记录与录像保存在云端的 `--output` 目录。

## 网站文件

- `server.mjs`：静态服务器、场景验证、演示状态流、模型服务代理。
- `public/app.js`：编辑交互、历史撤销、导入导出、运行生命周期。
- `public/geometry.js`：前后端共享的旋转几何检测、坐标映射。
- `public/world.js`：Three.js 三维场景与机械臂动画。
- `API.md`：后续 Python 模型后端的接入约定。

默认仅监听 `127.0.0.1:4173`，供本机使用。正式公开部署时再配置认证、访问控制、任务队列、HTTPS和GPU资源管理。

公网演示版部署操作见 `DEPLOY.md`。生产环境使用 `NODE_ENV=production` 或设置 `HOST=0.0.0.0`，端口读取平台的 `PORT` 环境变量。`GET /api/health` 用于平台健康检查。
