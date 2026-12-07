# SDTry 单卡流程检验

本项目把 CTry.md 的绑定、标定、配对、训练、复验、证据复算缩小到一张 NVIDIA L40。目标模型为固定 revision 的 SmolLM2-135M-Instruct。三种解码方式共享目标权重、tokenizer、模板、BF16 精度和 eager 前向。AR 逐 token 解码；lookup 从上下文检索候选；trained 使用主模型冻结的词嵌入和输出层，中间增加一个经蒸馏训练的投影。两种草稿每轮提出三个 token，由目标模型一次前向验证整块。

## 在服务器上运行

需要 Linux、Git、curl、flock、Python 3.10、可用的 CUDA 12.4 驱动，以及一张有至少 3 GiB 空闲显存且支持 BF16 的 GPU。首次安装 PyTorch 及其依赖需要数 GB 缓存空间。先用 `nvidia-smi` 检查当前占用。在新机器上执行：

```bash
git clone --branch main https://github.com/WHYFeature/SDTry.git
cd SDTry
PYTHON=python3.10 GPU_ID=0 bash run.sh
```

默认从 Hugging Face 下载。该服务器可用以下镜像参数启动，全套文件仍须通过 binding/model.json 中的固定摘要。权重按 SHA-256 核验，配置和 tokenizer 按上游 Git blob ID 核验。

```bash
HF_ENDPOINT=https://modelscope.cn/models SDTRY_MIRROR_REVISION=master \
  PYTHON=/opt/conda/envs/py310/bin/python GPU_ID=0 bash run.sh
```

## 配置与证据

| 目录 | 内容 |
|---|---|
| binding、campaign | 固定模型文件和运行参数。单卡、并发 1、关闭 KV 与前缀缓存，全前缀重算 |
| corpus | 服务器上按规则生成数学、代码、对话提示，记录模板后的 token ID、长度和哈希，检查三组数据去重与重复构建 |
| train | 冻结基座，导出 8 个短样本的嵌入与最终隐藏状态，用教师完整分布训练投影一步，校验梯度和 checkpoint 重载 |
| rig | 同进程 CUDA 参考实现，逐请求记录输出 token、到达时刻、草稿及验证轮计数 |
| ledger、analysis | SHA-256 校验、SQLite 台账重建、从台账生成报告 |
| .cache、evidence、reports | 远端生成的权重、环境、训练文件、原始证据和报告，全部由 Git 忽略 |

贪心阶段每臂 60 个提示，要求三个臂全序列相同。选取 3 条留出提示，独立逐位置重放训练头的实际提议，复核块验证的接受数。采样阶段使用相同的温度、top-p 和固定 16-token 输出，按点质量草稿的拒绝采样算法处理被拒提议。闭环三次交替执行，再以闭环实测速率最小值的 25%、75% 为公共速率独立产生开环到达事件。每轮排除预热。开环 TTFT 从生产线程实际入队算起，包含排队时间。每条投机请求均检查预填首 token、接受数、轮数和末轮截断是否对账。

每次运行使用独立 UTC 编号。出现校验失败时进程返回非零，现场保存在对应 evidence 目录。通过后入口两次重建台账并逐字节比较报告。可单独执行：

```bash
run_id=<替换为输出中的运行编号>
.cache/venv/bin/python -m ledger.rebuild "evidence/$run_id" "reports/$run_id/ledger.sqlite"
.cache/venv/bin/python -m analysis.report "reports/$run_id/ledger.sqlite" | cmp - "reports/$run_id/report.json"
```

## 通过 main 部署和回传

源码和配置在本地 `main` 提交后，用 `git push origin main` 发布。服务器在 SDTry 仓库的 `main` 上运行 `git pull --ff-only origin main` 部署。模型和请求集由脚本在运行机器上准备。

实验报告也提交到同一个 `main`。在服务器设置 `run_id` 为已通过复算的运行编号，执行：

```bash
git switch main
git pull --ff-only origin main
report="reports/${run_id:?请设置运行编号}/report.json"
git add -f -- "$report"
git commit --only -m "Publish validated report $run_id" -- "$report"
```

服务器有 GitHub 写权限时，执行 `git push origin main`，再在本地执行 `git pull --ff-only origin main`。当前实验服务器通过本地已有的 GitHub 写权限回传。将 `SDTRY_SERVER_GIT_URL` 设为实验服务器仓库的 SSH URL，然后在本地执行：

```bash
git switch main
git pull --ff-only origin main
git pull --ff-only "$SDTRY_SERVER_GIT_URL" main
git push origin main
```

回传后，服务器再执行 `git pull --ff-only origin main`。核对本地和服务器的 `git rev-parse HEAD` 与 `git ls-remote origin refs/heads/main` 的提交号。原始请求、证据、权重和日志继续由 Git 忽略。已发布的[单卡验证报告](reports/20261207T095613273831Z/report.json)记录了运行版本和证据摘要。

## 解释范围

三臂的目标前向均右填充到 128 位，因果掩码保证真实前缀只读取自身及以前的位置。保持相同的矩阵形状可以复现 BF16 贪心比较。实测同一前缀在 54 位和 57 位前向中，最高两项从 25.25/25.125 变成并列的 25.125，改变了 argmax。该固定宽度计入运行规格及吞吐测量。

这是进程内的短上下文演练。每个重复共享模型进程，TTFT 和 TPOT 反映本机解码交付时间。每个采样段仅 6 条，矩阵使用三类模板生成的短输入。此配置可检验正确性、训练绑定、负载调度和复算；正式 vLLM 服务、DSpark/CED/mHC、长上下文 72 格、多卡、统计选优需要分别在目标配置下验证。
