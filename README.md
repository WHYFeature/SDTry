# SDTry · 单张 L40 / RTX 4090 投机解码演练

用同一份 Qwen3-4B BF16 权重，先运行普通自回归解码（AR），再启用为该模型训练的 DFlash-b16 草稿头。每个验证块最多送验 15 个草稿 token。项目复用主实验的流式客户端、日志校验、逐 token 比对和指标计算，可以用一张卡演练从机器部署到报告复算的全过程。[目标模型](https://huggingface.co/Qwen/Qwen3-4B) · [DFlash 模型卡](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16)

## 从 Git 开始

**Linux 原生运行（L40）**。在数据盘的仓库目录执行 `GPU_ID=0 SDTRY_RUNTIME=native bash run.sh`。脚本在 `.cache/` 中安装 Python 3.12、vLLM 0.22.0 CUDA 12.9 版及对应 PyTorch。较早的数据中心驱动使用 NVIDIA 官方兼容库，仅在实验进程中加载。需要可运行的 Python/pip（支持 `/opt/conda/bin/python`）、curl、dpkg-deb、flock 和 NVIDIA 驱动。运行环境、模型缓存和结果均位于项目数据盘。可通过 `HF_ENDPOINT` 配置模型下载入口，通过 `SDTRY_PYPI` 选择 Python 包索引。

原生模式在本机生成 60 条短题（数学、代码、对话各 20 条）和两档库存计算任务，使用 `requests/generated.sha256` 校验。两档均为 8 条不同输入，保留 1024/256/并发 1、2048/1024/并发 8 两个负载格和全部冷暖重复。对比结果须注明输入来源为 `generated`。服务仅在回环端口 18031 监听，可用 `SDTRY_PORT` 覆盖。

对显存达到 40 GiB 的卡，原生入口为两种方法各配置 6 GiB KV 缓存（`SDTRY_KV_BYTES`）。该设置避免共享机器上其他进程释放显存时干扰启动探测。首次运行会验证 BF16 矩阵乘法；同卡其他作业仍可能影响时延和吞吐。

**Docker 运行（原主实验输入）**。默认入口 `bash run.sh` 在 Docker 可用时使用以下路径，否则选择原生运行。

准备 Linux x86-64、空闲的 24 GB RTX 4090、Git、Docker Engine 和可用的 NVIDIA Container Toolkit。宿主驱动须能运行锁定的 vLLM 容器。首次运行需要访问 GitHub、Docker Hub、Hugging Face 及其权重下载服务，并有权读取主实验仓库。请为 Docker 镜像、两份模型和缓存预留数十 GB 磁盘空间。

```bash
git clone https://github.com/WHYFeature/SDTry.git
cd SDTry
bash run.sh
```

默认使用第 0 张卡。比如要改用第 1 张卡，并将下载缓存保存在数据盘，可执行 `GPU_ID=1 SDTRY_CACHE=/mnt/data/sdtry-cache bash run.sh`。脚本将容器内服务绑定在回环地址；宿主机无需安装 PyTorch 或开放 API 端口。

首次执行从主实验固定提交取得两份原始请求文件，构建镜像并运行 CPU 自测。随后容器检查 CUDA、空闲显存和 BF16 算子，下载固定权重，生成请求，核对 Git 中的 SHA-256。后续运行复用缓存，每次创建新的结果目录。宿主的 Docker 镜像缓存与 `SDTRY_CACHE` 分别占用空间。

## 预期流程

| 顺序 | 档位 | 输入与输出 | 正式请求 |
|---|---|---|---:|
| 1 | greedy，冷缓存，AR → DFlash | 数学、代码、对话各 20 条；自然 EOS，最多 256 token | 每种方法 60 条 |
| 2 | stochastic，数学，并发 1 | 模板后输入 1024 token，强制输出 256 token | 每次 8 条 |
| 3 | stochastic，数学，并发 8 | 模板后输入 2048 token，强制输出 1024 token | 每次 24 条 |

保留主实验同一批 60 条冒烟提示，并用当前模型的聊天模板重算长度。性能格从主实验 8 条数学材料截取参考文本、保留末尾提问，按 Qwen tokenizer 固定到目标长度。第二格对应主实验的 `math-8192-1024-c8`，本次记录为 `math-2048-1024-c8`。全部 76 条样本均带提示 token ID 的 SHA-256；冒烟启动时通过 vLLM 的 `/tokenize` 再次逐条核对。

冒烟使用温度 0、seed 42、关闭 thinking。核对完整序列和首 128 token；短回复核对全长。每处不一致保存样本 ID、首个分歧位置及双方 token。沿用主实验建议的 95% 前缀对齐门限，即 60 条中至少 57 条达标。完整序列相同数独立展示。

性能采用温度 1、top_p 0.95、top_k -1、seed 42，忽略 EOS。每格先冷后暖，每种缓存状态重复三次，每次依次启动独立的 AR 和 DFlash 服务。冷态关闭前缀缓存，暖态开启，实际值从引擎指标读取。每次启动重放 1 条预热，随后按冻结顺序循环整轮。服务端验证直方图和客户端计时都在预热结束后划定测量边界。全程正常完成共启动 **26 次服务**，其中冒烟 2 次、性能 24 次。可从终端的格名、缓存状态和重复号查看进度。

每条请求限时 120 秒。失败时保留本次目录并重跑该配对，第二次失败则退出，保留 `incomplete` 状态及具体错误。只有成功配对进入汇总；原失败配对中留下的请求日志仍可单独复核。

## 结果与复算

宿主机 `results/<UTC运行编号>/` 保存下列产物。根目录的 `status.json` 给出流程状态、已纳入报告的配对以及失败和补跑记录。

- `environment.json` 保存机器、驱动、CUDA、镜像和工程提交信息。`requests/` 保存本次冻结输入、长度、顺序和哈希。
- 每个配对包含 `ar/`、`dflash/`，分别留存启动参数、服务日志、运行清单、发送及终态日志。冒烟配对额外生成 `token_alignment.json`。
- `metrics.json` 和 `comparison.md` 使用主实验公式计算 TTFT、TPOT 的 P50/P95、成功输出吞吐、超时/中断数及 SLO 双门限扫描。计时窗口包含失败请求占用的时间，单 token 回复 TPOT 为空。每格报告三次重复的中位数、众数区间和 10% 波动标记。JSON 另含首条实测 TTFT、逐配对吞吐倍率、TPOT 降幅和逐门限 goodput 比值。
- DFlash 在锁定版本的调度器验证统计点采集“实际送验长度、接受长度”联合直方图，以测量批前后增量计算接受率、每轮平均接受长度和第 k 位条件接受率。分母分别为实际送验数、验证轮数，以及送验到该位置且此前各位均接受的轮数。bonus token 只进入输出统计。AR 投机字段显示 `n/a`。独立的提议总数、草稿与验证耗时及 GPU 峰值在此实现中缺少对应测点，报告标为未采集；开销占比随之留空。[指标定义](metrics/definitions.md)
- 读数时可参考主实验建议线：第一格平均接受长度 ≥ 2.5，同格 TPOT 降幅 ≥ 30% 或吞吐倍率 ≥ 1.5。goodput 提升目标需先选定双门限。流程完成状态、正确性对齐率和实际收益分别报告。单卡第二格的读数适用于 2048-token 输入。

同一提交下，可用已构建镜像从成功配对的原始日志重新计算报告。把最后的目录名替换为实际运行编号。

```bash
run_id=20261207T120000000000Z  # 替换为实际运行编号
docker run --rm --entrypoint python -v "$PWD/results:/results" \
  "sdtry:$(git rev-parse --short=12 HEAD)" reporting.py "/results/$run_id"
```

## 数据和版本

Git 跟踪源码、配置、原始数据来源提交、冻结哈希及三组微型手算用例。请求正文在部署时生成，权重、数据集、逐请求日志、缓存与结果目录由 `.gitignore` 排除。Docker 构建上下文也采用允许清单。回传代码前可用 `git status --short` 和 `git diff --cached --stat` 查看本次内容。

主实验来源为 [SD 固定提交](https://github.com/WHYFeature/SD/tree/fafd5cd362a49d58a40c5920495dfc898e5bd614/src)。沿用 client、evaluation、metrics 和 tools 中相关实现，并适配请求冻结、计数采样边界、Qwen 清单与较小矩阵。[原评测协议](https://github.com/WHYFeature/SD/blob/fafd5cd362a49d58a40c5920495dfc898e5bd614/src/evaluation/protocol.md) · [实际验证计数入口](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/spec_decode/metrics.py)

模型提交锁在 `settings.py`；vLLM 0.22.0 及其 PyTorch、CUDA 和 Python 依赖由 Dockerfile 的镜像摘要锁定。首次部署验证以该机器生成的 `environment.json`、`token_alignment.json` 和 `status.json` 为准。

## 故障定位

| 现象 | 检查位置与恢复方式 |
|---|---|
| Git 获取输入失败 | 在宿主机检查能否读取主实验 GitHub 仓库和对应提交，再次运行入口。 |
| 容器无法使用 GPU 或驱动版本不兼容 | 检查宿主机 `nvidia-smi`、Docker 的 NVIDIA runtime 和选卡；先恢复容器内 CUDA 可用性。 |
| 拉取镜像、下载权重中断 | 检查注册表、Hugging Face 网络连通性和缓存盘剩余空间，保留缓存后重跑。 |
| 服务启动失败或 OOM | 查看失败配对的 `service.log`、`argv.json` 和 `environment.json`；确认所选卡空闲。 |
| 缓存、token ID、计数或正确性未通过 | 查看失败配对的 `cache-config.txt`、收发日志、直方图快照和对齐文件；状态中保留原配对及补跑编号。 |
