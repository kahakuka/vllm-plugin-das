# HY4-Channel D 端 K5 性能验证

固定正式版 W4A8、输入 122112、输出 1078、16 卡 TP2 DP8 EP16，单启 D 服务。DecodeBenchConnector 使用 kv_both，startup_fill 为 true。DFly 设置 num_speculative_tokens=5、rejection_sample_method=synthetic、synthetic_acceptance_length=4.0。历史 K3 结果只作对照。

在同一容器的新目录中执行 python3 rebuild15.py，从 ../target12k/validated.tar.gz 校验并还原 pages44，再依次应用 wide56.patch 和 k5.patch。需要已有的 ../payloads。使用 python3 -u start_at.py >logs/controller.log 2>&1 启动唯一控制器。创建 STOP 文件可停止本目录的实验。运行日志在 logs，逐请求数据在 runs。

以所有请求的客户端 mean TPOT 未舍入值严格小于 25 ms 和单卡输出 TPM 至少 9000 为目标。单卡 TPM 等于成功请求数乘以 1078 和 60，再除以总秒数和 16。十波全部成功、长度正确、零抢占、实测 K=5、平均接受长度与 4 之差小于 0.05 才验收。P95 只记录。运行 python3 report.py 复算，使用 python3 check_pages44.py runs/配置/档位 复核服务端计数。达标并释放服务后运行 python3 finalize15.py 打包。

## 12 月 29 日 K5 对照

每请求校验 6 行，扩展 D576、词表投影、Q BMM 和索引分片。MQA 每组 2 行。首轮同一服务依次测 104、80、64、48 并发。第二轮前用 tune_k5.py 独立测试 INT8 投影，仅保留结果逐位相同且耗时中位数降低超过 2% 的方案。已在独立目录重建并逐文件比对 k5、wide56、运行计划及基准脚本。

## K5 阶段耗时

diag_profile78 在 104 并发采集各卡各层计时和专家负载。使用 python3 read78.py 汇总每步全局 624 行的完整样本。python3 place78.py 使用独立的验证窗口和复核窗口筛选专家排列，达到阈值才生成候选 tiles78.json。此诊断配置不参与验收。latency44.py 使用实测间隔数，兼容合成命中长度波动。

## 当前版本 104 并发

三波 312/312，客户端 mean TPOT 34.55286 ms，P95 35.80210 ms，输出 2860.48456 tok/s，2.65351 RPS，单卡 10726.82 TPM。实测 K=5，平均接受长度 3.98893，零抢占。延迟和吞吐均未达标。k5_c104_config.json 来自进程参数，k5_c104_client.json 保留逐请求结果。容器中运行 python3 verify_k5.py runs/k5_c104/c104x3 复核并生成 k5_c104_stats.txt 所列数据。

## 六行索引候选

bench_mqa6.py 在两个服务之间使用一张空闲卡，对比当前每两行读取索引页的实现与 mqa6.py 每六行读取一次的实现。比较每请求和每行两种长度表示、输出张量逐位一致性以及图回放耗时。记录在 logs/bench_mqa6.log，不自动将候选用于服务。K5 验收条件已通过 14 项离线边界测试。

## 小批次 DFly 对照

基线追加 56 和 40 并发。下一轮 k5_c80 使用 small5，扩展每 DP 组 4 至 7 条序列的词表投影和 TP2 局部最大值归约。启动前 check_small5.py 比对两个分片的完整 logits 和全局选词。服务还会启用新筛选的 INT8 计划，该轮变化涉及两项，不能仅归因于词表投影。重建已核对 small5 和全部基线文件。

## K5 同服务三波实测

k5_baseline.csv 包含 104、80、64、56、48、40 并发的实测结果。1176/1176 请求全部成功、零抢占、实际平均接受长度 3.98893。最低客户端 mean TPOT 为 40 并发的 25.04068 ms，六档均未达标。k5_baseline.txt 记录分批数据。将 k5_baseline.tar.gz 解压到独立空目录，运行 python3 verify_k5.py runs/k5_c104/c*x3 可复核。下一轮小批次优化补测 40 和 32 并发。

## K5 每卡 9000 TPM 验收

目录名沿用 target15k。三波筛选达到目标时直接进入十波复测，接近目标且通过时延校验的档位也可在筛选结束后复测。profile48 用于采集每个 DP 组 8 个请求、每请求 6 行的分层耗时，诊断轮不参与验收。复测会沿用原服务配置，使用 verify_k5.py 核查原始数据。

## 64 并发性能定位

check_mqa_48.py 在两个服务之间验证 6 行分组与 2 行分组的结果，同时检查分块边界、尾部和无效行。read48.py 将 48 行满载下的 MoE、DFly 调用拆分计时。tune_hipc52.py 48 对实际路由负载做调度筛选，只有每个有效行输出一致且两个采样窗口均提速超过 2% 才写入候选值。诊断结果不会自动覆盖线上内核。

## small5 八档短测

k5_small5.csv 保存三波实测，k5_small5.txt 为逐档复算结果，k5_small5.tar.gz 包含逐请求耗时、Prometheus 前后快照、实际启动参数与 INT8 调优文件。1356 个请求全部通过长度及命中校验，无抢占。时延合格的最高单卡吞吐为 48 并发下的 7187.76 TPM，mean TPOT 为 24.17806 ms，尚未达到 9000 TPM。

### K5 每个 DP 48 行的诊断与候选配置

- diag_profile48 的 64 并发三波诊断完成 192/192，带计时点的客户端 mean TPOT 为 27.13036 ms。该轮仅定位瓶颈。分段时钟、实测配置和微测结果在 profile48_logs.tar.gz。
- fast48.patch 以 small5 为基线。K5 按 6 行共享索引键，跨页时仅对循环次数变化的分区重跑双行内核。两种长度表示和 1 至 7 的批量均通过逐元素比较，仅为批量 3、4、5 启用。在批量 4 的逐行长度测试中，163.93 µs 降到 149.89 µs。
- 48 行容量下的两种 HIPC 投影均选 MODE 1322、PERSISTENT_MULTIPLIER 8。训练和保留样本的有效行逐元素一致，最保守的耗时降幅分别为 5.31% 和 11.27%。
- tiles48.json 每层仅重排 256 个专家的位置。独立样本的四个负载指标均值为原配置的 96.61%。k5_tiles48 和 k5_fast48 分别使用新旧布局。以上均为候选参数，验收仍需客户端十波长测。

### 稀疏注意力微测

在 k5_tiles48 服务启动前独占空闲卡运行 tune_mla48.py，覆盖独立索引和部分重合索引。逐项核对输出、最大值与 logsumexp，再对有加速的组合检查越界、无效索引及有无 sink 两种状态。日志位于 logs/tune_mla48.log，结果不会自动替换服务内核。

### 服务参数校验

受控测试在服务就绪后读取当前进程的投机解码与 KV 传输参数，仅将这两个 JSON 保存为 active_config.json。DFly 开 5、合成命中长度 4.0、DecodeBenchConnector、kv_both 或 startup_fill 不符时停止该轮。手动启动的客户端行为保持不变。

### 64 并发对照与 TP2 通信测量

k5_64slot.tar.gz 保存三波测量和预热、原始计时、服务参数、核验输出及 MLA 调参日志。64 并发动态分配的客户端 mean TPOT 为 26.35188 ms，单卡 8751.71 TPM。64 与 62 的固定分配分别为 26.62207 与 26.29398 ms。三组 570 个请求全部成功，零抢占，均未达到延迟要求。MLA 的 17 组候选没有同时通过一致性及两类输入至少 2% 加速筛选。

k5_fast48 服务启动前运行 tune_tp48.py。8 对 TP 卡分两轮轮换默认通道数及 2、4、8 通道，在图内验证 48 行 reduce-scatter、24 行 all-gather 与索引 all-gather。每轮使用新进程组，通道参数只作用于测试子进程。按 77 层 MoE 和 20 层索引估算通信开销，最终以客户端长测为准。

### TP2 直接聚合候选

gather48 以 fast48 为基础。仅将 TP2 第 0 维连续的 24×6144 BF16 隐状态与 24×2048 INT32 索引改用当前流的 PyNccl all_gather。试验服务启动前在独立的两张卡上与 Gloo 聚合结果逐元素比较，覆盖常规执行和四次变更输入的图回放。校验失败将跳过该候选。服务日志中的 HY4 K5 direct TP2 gather active 记录实际命中的形状。

### K5 专家重排实测

k5_tiles48.csv 与 k5_tiles48.tar.gz 保存 4 档三波测试数据、运行参数和逐请求复核日志。738 个请求全部成功，抢占为 0，实测 K 为 5，平均接受长度为 3.98893。56 并发的客户端 mean TPOT 为 24.9006 ms，单卡 8059.86 TPM。固定分配 64 并发为 25.8393 ms、8916.44 TPM。均未达到双指标。