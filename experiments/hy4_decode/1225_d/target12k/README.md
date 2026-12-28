# HY4 单卡 12000 TPM 试验

预约开始时间为北京时间 2026-12-29 00:30。启动前不查询设备。使用原 16 卡容器、原样本及 `../target9k` 的 sgate 基线。实验保留全部 2048 个稀疏注意力键，分块内核覆盖上限从 32 提至 48 个查询行。先测每组 10 个序列，随后比较奇数批分片、每组 12 个序列、专家映射与硬件队列数。

在独立、可写的 Linux 实验副本中，从本目录运行 `python3 prepare.py` 一次，确保 `../payloads/ready` 可用。复现 12 月 29 日扩展队列时，在首次启动前依次运行以下命令。

```bash
python3 build_odd.py
python3 build_diag.py
python3 build_lt.py
python3 check_tail.py
python3 build_tail.py
python3 build_shared.py
python3 build_moe.py hook
python3 build_moe.py
python3 build_diag44.py
cp plan_run.json plan.json
```

`odd40` 将每组 9 个请求的索引分为两组各 5 个，合并时丢弃重复的边界请求。用 `slot72x3` 与 `wide40` 比较。`diag_wide` 在全局 rank 0 记录各层时间，运行 `python3 ../target9k/read_ticks.py wide_ticks` 查看。诊断轮不参与达标判定。

`diag_wide` 在启动服务前单独运行 `tune_wide.py`，测试 36、40、44、48 行的 INT8 投影。仅在输出与默认方案逐位一致且五次测量的中位耗时下降超过 2% 时保留该形状的计划。结果写入 `logs/tune_wide.log`，`odd44lt`、`odd44tail`、`shared44lt`、`moe44lt` 和 `diag_moe44` 使用新目录 `lt_wide`。其余配置继续读取原 `ltplans`。对照 `odd40` 的 80 并发和 `odd44lt` 的 80 并发时，注意后者还提高了序列上限。

`odd44tail` 在 `odd44lt` 基础上启用已有的 ByteLevel 流式解码器前缀优化，送入模型的 122112 个 token 保持不变。`check_tail.py` 对比 33 个样本各 128 个输出片段。首次 CPU 测试 4224 个片段逐个一致，初始化和首个片段合计耗时中位数从 38.53 ms 降至 0.82 ms。这项测试无法代替完整服务的客户端计时。

启动时执行 `python3 -u start_at.py`。控制器使用独占锁，等待 16 张卡空闲后启动服务。控制器不会停止其他容器。日志位于 `logs/`，逐请求数据位于 `runs/`。生成 `all.csv` 和 `long_pass.csv` 用 `python3 report.py`。

输入 122112、输出 1078。短测筛选后，按吞吐最高的延迟合格档做十波长测。长度与成功数、服务端完成数、抢占和 DFly 接受长度校验通过，且客户端 mean TPOT 严格小于 25 ms、单卡输出 TPM 至少 12000 才写入 `confirmed.json`。首轮达标即释放本任务资源。队列跑完后控制器等待新计划，追加配置时原子替换 `plan.json`。手动停止用 `touch STOP`。

## 12 月 29 日第一轮

`wide40` 的 80 并发 240 请求全部成功，客户端 mean TPOT 25.54472 ms，单卡 11083.37 TPM。64 并发短测为 24.76334 ms，640 请求长测为 25.24496 ms、9240.05 TPM，均未同时达到两个目标。按 80 并发实测每波总耗时减去平均生成耗时，剩余约 1667 ms。若这个开销不变，80 并发需要约 23.48 ms 才能达到吞吐目标。

离线测试的 32 个形状输出均与默认算法逐位一致，保留了 17 个计划。44×6144×8192 的投影中位耗时从 54.04 µs 降至 43.92 µs。该结果只适用于单算子。`gfx938_64_additions.json` 记录本次新增的文件名和方案名，复测脚本默认在本机重新选取方案。

## 80 并发诊断和共享专家实验

`diag_wide` 的 160 请求全部成功，客户端 mean TPOT 25.53832 ms、单卡 11148.08 TPM。用 `python3 ../target9k/read_ticks.py wide_ticks` 分析 rank 0 时间戳。`wide_ticks_00768.npy` 中 127 个步长的中位数为 102.68 ms，主模型 90.94 ms，后续阶段 11.72 ms。各层累计 MLA 段约 19.45 ms，MoE 第二次矩阵乘法结束至 MLP 返回约 13.76 ms。后一段包括共享专家、通信及其等待，无法单独归因于通信。

生成 `oddlt` 后执行 `python3 build_shared.py`，生成独立的 `sharedlt` 目录和差异文件。共享专家的两个投影均为本地计算时，实验优先使用已有的辅助流与事件同步机制，使共享专家能与路由专家并行。脚本验证了 13 种分支条件。服务启动后检查日志中是否出现 `HY4 replicated shared FFN using runner auxiliary stream`。实际收益以客户端测试为准。

## 88 并发和专家矩阵乘法调度

`odd44lt` 的 88 并发三波共 264 个请求，客户端 mean TPOT 26.27414 ms，单卡 11903.41 TPM。固定槽位的 88 并发为 26.83788 ms、11712.44 TPM。80 并发为 26.58422 ms、10765.04 TPM。三个短测均未通过时延要求。

生成 `oddlt` 后用 `python3 build_moe.py hook` 添加服务启动前的离线微测。仅在 `D_TUNE_MOE=1` 且无 `moe_hints.json` 时运行。脚本按 352/512 缩放旧的 512 行路由记录，使用当前专家布局，分别按总行数、16 行块数和 32 行块数选取负载最高的 rank。24 组样本保存在 `moe_counts.json`，用于比较两次 W4A8 矩阵乘法的调度。各候选的全部有效行必须与原方案逐位一致，且中位耗时至少降低 2% 才考虑切换。这里的估算样本只供筛选。

核查 `logs/tune_moe.log` 后可执行 `python3 build_moe.py` 为新调度生成独立的 `moelt` 目录和差异文件。只对指定的两种投影尺寸、704 行容量和原始提示值 16 生效。没有符合条件的方案时保留原服务配置。

## 88 并发实测和分段计时

`odd44tail` 减少了首字等待，88 并发客户端 mean TPOT 为 26.60766 ms，单卡 11868.45 TPM。80 并发为 26.47656 ms，单卡 10913.83 TPM。均未达标。`moe44lt` 继续使用 `odd44lt` 的前端设置。

离线微测结果保存在 `moe_bench.txt`。第一段矩阵乘法保留提示值 16。第二段改用 32，在相同的 24 组输入上中位耗时从 72.451 µs 降至 62.414 µs。13 个调度方案的有效行均与对应基准逐位一致。仓库附带实测 `moe_hints.json`，按前面的命令可复现实验配置。需要重新筛选时，在空闲 GPU 上单独运行 `tune_moe.py`，并在生成 `moelt` 前核对选择结果。

`diag_moe44` 记录各卡每层专家行数和 DFly 各阶段的 GPU 时间戳。进入试验目录执行 `python3 read_diag44.py`，仅读取 16 个 rank 文件都已生成、77 个 MoE 层各自路由总数均为 352×8 的样本。诊断包含额外采样开销，不用于性能验收。
