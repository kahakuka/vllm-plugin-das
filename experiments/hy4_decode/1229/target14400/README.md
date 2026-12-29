

# HY4-Channel D 端调优

客户端未舍入 mean TPOT < 25 ms，单卡输出 TPM ≥ 14400。固定 16 卡 TP2 DP8 EP16、122112/1078、DFly K5 合成命中 4。以十波为准。diag_ 前缀的结果仅用于分析。

在 xiabo_vllm_1221 的独立目录中解压 assets72.tar.gz，建立 logs/profile72 和 runs 目录，payloads 链接至 1225_d/payloads。用 bash restore.sh agmask48 还原基线。分别复制 agmask48 到 profile72 和 wide72，以 patch -p1 --fuzz=0 在对应目录应用 profile72.patch 与 wide72.patch。hipc72 从 wide72 同样应用 hipc72.patch 得到。使用计划前核对 GPU 空闲情况。原测试中试验由 start_at.py 串行控制，完成测试后以 STOP 退出。

96 并发诊断的 288 个请求全部成功，实际接受长度 3.98893，无抢占。logs/read72.log 为带计时开销的分层统计。checks72.tar.gz 保存 TP2、D576 和 HIPC 的逐元素测试日志。HIPC 的 72 行配置只在 hint=32 且输出槽为 16×1152 时生效。专家重排的留出集平均改善不足 1%，保留 tiles48.json。

## 中间并发档位和独立校验

mid72 在 hipc72 上应用 mid72.patch，运行前用 preflight_mid.sh 分别比对 54、60、66 行 TP2 通信和稀疏注意力输出。probes72.sh 在两次服务之间运行查询投影拼接、部分 KV 保留及门控量化的离线测试，候选结果不会自动用于服务。

对长测目录执行 python3 record_best.py runs/配置_confirm/c并发数x10。脚本核对服务参数和逐请求结果，通过客户端延迟且刷新记录时创建同级 best_单卡TPM 目录。该目录按整数部分命名，保留原目录。14400 验收门槛独立判断。

### K5 72 行基线
96 并发三波 32.0057 ms，10733.11 TPM。64 并发 25.3032 ms，9119.73 TPM。均未通过延迟门槛。rank72 为待实测的专家排列。

### hybrid72
从 mid72 构建，使用已逐元素验证的 Q 投影拼接及门控量化。72 行门控保留原实现。check_rank72.py 检查 77 层的双向专家映射。独立进程在服务切换期间测试 D576、投影、专家矩阵乘法及通信缓冲区步长。

### tiled72
以 hybrid72 为基础，提取 probes_mid72.tar.gz 中的 lt72 与校验日志。72 行注意力使用正序读取，接口保留掩码和原归约顺序。三波 mean TPOT 小于 25 ms 且 TPM 达到 9050 时触发十波复测，验收阈值仍为 14400。

### 中间批量与合并调度

k5_mid72 在 80、72 并发的客户端 mean TPOT 分别为 27.3204、26.1422 ms，64 并发为 25.2717 ms，未过线。tune_merge72.py 在原算子和每种合并调度下成对重放，输出向量、最大值和对数归一化量均须一致。k5_tight48 保留 tiled72 计算路径并缩小图容量以隔离其影响。