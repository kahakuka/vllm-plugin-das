

# HY4-Channel D 端调优

客户端未舍入 mean TPOT < 25 ms，单卡输出 TPM ≥ 14400。固定 16 卡 TP2 DP8 EP16、122112/1078、DFly K5 合成命中 4。以十波为准。diag_ 前缀的结果仅用于分析。

在 xiabo_vllm_1221 的独立目录中解压 assets72.tar.gz，建立 logs/profile72 和 runs 目录，payloads 链接至 1225_d/payloads。用 bash restore.sh agmask48 还原基线。分别复制 agmask48 到 profile72 和 wide72，以 patch -p1 --fuzz=0 在对应目录应用 profile72.patch 与 wide72.patch。hipc72 从 wide72 同样应用 hipc72.patch 得到。使用计划前核对 GPU 空闲情况。原测试中试验由 start_at.py 串行控制，完成测试后以 STOP 退出。

96 并发诊断的 288 个请求全部成功，实际接受长度 3.98893，无抢占。logs/read72.log 为带计时开销的分层统计。checks72.tar.gz 保存 TP2、D576 和 HIPC 的逐元素测试日志。HIPC 的 72 行配置只在 hint=32 且输出槽为 16×1152 时生效。专家重排的留出集平均改善不足 1%，保留 tiles48.json。