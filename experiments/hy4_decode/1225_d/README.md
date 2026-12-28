# HY4-Channel 单独 Decode 测试

在 10.41.101.126 的 xiabo_vllm_1221 容器使用 /model_copy/Hy4-Channel-INT4-w4a8。服务只监听 127.0.0.1:29330。实验目录为 /home/shantf/hy4_test/xiabo/033/1225_d。

## 实测结果

没有一轮同时满足两项要求。完成 316 个非诊断档位，共 98,319 个请求，其中 16 卡 309 档、97,479 个请求，另含 8 卡对照。共计 35 个长测档位。纳入统计的各档均无失败及抢占，客户端完成数与服务端计数一致。

2026-12-26 07:53:59（东八区）确认服务进程已退出，29330 和 29331 端口已关闭，16 卡各占 2 MiB。守护进程于 07:54:06 再次确认本任务进程列表为空。详见 logs/guard.log。未停止其他容器。

打开 [performance.html](performance.html) 可按长短测筛选 16 卡结果，在散点上悬停查看对应组名。[results.csv](results.csv) 还包含 8 卡对照，运行 `python3 analyze.py`、`python3 chart.py` 可在容器原实验目录重新生成。

| 组名 | 并发 × 波数 | 客户端 TPOT (ms) | 服务端 TPOT (ms) | 单卡输出 TPM |
| --- | ---: | ---: | ---: | ---: |
| ref5 基线 | 128 × 1 | 43.81 | 45.15 | 9,187 |
| k5_matched | 128 × 3 | 36.85 | 37.21 | 12,588 |
| k3_mapped | 128 × 3 | 30.66 | 31.34 | 14,667 |
| k3_mapSLA | 128 × 10 | 31.01 | 31.33 | 14,935 |
| k3_mapSLA | 192 × 10 | 37.86 | 38.31 | 18,302 |
| k3_edge | 192 × 10 | 37.86 | 38.22 | 18,414 |
| k3_map64 | 256 × 4 | 36.84 | 37.58 | 24,591 |
| k3_map768 | 256 × 10 | 38.14 | 38.63 | 24,186 |
| k3_peakrep | 256 × 10 | 40.50 | 40.97 | 22,857 |
| k3_mapm16_p32 | 48 × 3 | 24.95 | 25.35 | 6,907 |
| k3_small8 | 48 × 10 | 25.09 | 25.33 | 6,963 |
| k3_lowrep | 48 × 10 | 25.21 | 25.41 | 6,936 |
| k3_tile8 | 48 × 10 | 25.1360 | 25.3486 | 6,955 |
| k3_tile8 | 46 × 10 | 25.0106 | 25.2194 | 6,711 |
| k3_tile8 | 44 × 10 | 24.9945 | 25.2023 | 6,409 |
| k3_tile8 | 42 × 10 | 24.9463 | 25.1369 | 6,136 |
| k3_tile8 | 40 × 10 | 24.7588 | 24.9477 | 5,918 |
| k3_dual2 | 40 × 10 | 24.92 | 25.11 | 5,874 |
| k3_small8 | 40 × 10 | 24.93 | 25.09 | 5,871 |
| k3_lowrep | 40 × 10 | 24.93 | 25.11 | 5,860 |
| k3_small8 | 32 × 10 | 23.75 | 23.95 | 4,918 |
| k3_lowrep | 32 × 10 | 23.80 | 23.98 | 4,902 |

同配置重启后的两次 192 并发长测吞吐相差 0.61%，延迟仍超过目标约 12.86 ms。256 并发长测吞吐从 24,186 降到 22,857，降幅约 5.5%。K3 与 K5 比较时，批次上限和可捕获的图形状也随候选数调整。

低延迟配置 k3_tile8 使用 mapm16_p32 和 tiles.json，8 个 API 进程，每卡最多 8 条序列，批次上限 32 个 token。44 并发的客户端均值离阈值仅 0.0055 ms，服务端已超标。40 并发两种口径均小于 25 ms，但这个放置方案仅完成一次长测。32 并发的 k3_small8 和 k3_lowrep 采用相同参数，先后两次两种口径都低于 25 ms。

## 口径

- 同一轮必须同时满足客户端 mean TPOT < 25 ms、单卡输出 TPM > 18000、零失败、无抢占、实测平均接受长度与 4 的偏差小于 0.05。短测用于筛选，优先看请求数为并发数 10 倍的长测。服务端均值单列。
- 固定输入 122112、输出 1078，流式 completions，temperature 0.9、seed 0、ignore_eos。输入来自 1216/best_d 的 200 条正式版回放，后续用 1218_1 的正式版数据扩展到 609 条。共用 115984 个前缀 token，后接 6128 个 token。大于池大小时顺序循环。每次按序号对 DP 数取模固定路由。
- 记号 192x10 表示并发 192、总请求 1920。逐请求用末 token 到达与首 token 到达的时间差除以 1077，取算术平均。单卡 TPM 用成功请求数 × 1078 × 60 ÷ 整轮墙钟秒数 ÷ 卡数。吞吐包含首字和排空开销。CSV 的 card_during_generation 仅为理论换算，不能用于判定达标。
- DecodeBenchConnector 使用 kv_both 和 startup_fill=true，启动时以常量填充 KV，绕开真实 P 端计算与传输。保留真实 D 模型前向和 DFly 草稿，synthetic_acceptance_length=4.0。K5 用 5 个候选，K3 用 3 个候选。服务指标按 1 + 接受的草稿 token 数 ÷ 草稿轮次计算，尾部截断使均值约为 3.989。
- 微信原文需要登录，参考同机 1216/ai_infra_perf_prepare/inference_bench/pd_single/PROTOCOL.md 和用户指定的独立 D 设置。这里的结果用于评估模拟 KV 下的解码性能，无法证明真实 KV 回放、端到端 PD 或生成质量达标。

## 代码与原始记录

- 本地 prefill/vllm-plugin-das 下的 pd_policy.py、decode_graph.py 和 test_hy4_standard_decode_graph_cpu.py 包含连接器准入改动与测试。容器保留原安装包，通过 PYTHONPATH 启用独立副本。其余实验改动以增量补丁和脚本保存在本目录，避免将试验配置直接启用到其他服务。
- rebuild.py 记录叠加顺序。mapped 依次应用 connector、split、ragged、grouped、resident、native4、blocks、mapped。mapm16_p32 在此基础上调小 MoE 期望行数和激活并行度。balance.json 是按 77 层实测专家负载生成的放置表，tiles.json 用于分块对照。权重和路由使用同一映射。
- 稀疏注意力保留 2048 个键。分块累加有 BF16 舍入误差，TopK 同分时可能选取不同位置。常量 KV 会放大同分现象。微测记录包括 logs/topk1.log、logs/bmask1.log 和 logs/place.log。进入真实业务前需用真实 KV 复核精度和专家分布。
- results.csv 汇总已结束的非诊断档位。results.jsonl 含诊断记录。runs/组名/env.json 和 service.json 记录参数和日志路径，runs/组名/c档位/summary.json 为汇总。容器同时保留逐请求 bench.json、前后 Prometheus 快照、logs/tune.log、logs/guard.log 和 improvements 下按提升建立的子目录。
- 历史失败方案只用于排查。早期 balance 在启动探测时出现 VMFault，后续改用 mapped。zerocopy 缓冲区步长不匹配。初版 dual 的权重维度不匹配。不要直接重跑整份历史 plan.json。

## 在新的授权窗口复测

1. 在同一容器的 033 下另建空目录，复制本目录顶层的 py、sh、patch、balance.json、tiles.json 和 plan.json 文件，创建空 logs、runs 目录。保留历史目录与 STOP 文件。检查新目录的 lease.py，将 END 改为新获准的释放时间并预留清理余量。原窗口已设到 2026-12-26 07:55 东八区。
2. 在新目录执行 `python3 rebuild.py mapped mapped`、`python3 rebuild.py mapm16_p32 mapm16_p32`。这两条命令分别从容器原包生成各自目录。按顺序运行 `python3 prepare.py`、`python3 extend.py`，需要原数据相对路径不变。
3. 将新目录 plan.json 仅保留要复测的组，例如 k3_lowrep 和 k3_mapSLA。启动独立守护进程 `nohup python3 -u lease.py guard >logs/guard.log 2>&1 </dev/null &`，确认日志显示正确截止时间后运行 `python3 detach.py tune tune.py`。查看 logs/tune.log。结束后运行 `python3 analyze.py`。
4. 如需提前释放，在该次复测目录执行 `touch STOP`，守护进程会结束该目录标记的任务。用 `python3 lease.py list`、`rocm-smi --showmeminfo vram` 及端口状态核对释放。

## 2026-12-26 追加调优记录

本轮继续使用 `DecodeBenchConnector`、`kv_both`、`startup_fill=true`、DFly `synthetic_acceptance_length=4.0`、3 个 speculative tokens，固定输入 122112、输出 1078。所有有效长测均为 16 卡，接受长度约 3.98893，零失败，零抢占。

- `k3_b48_q1`，批上限 48，TPOT 33.735ms，服务端 TPOT 34.536ms，单卡 TPM 18131.6。
- `k3_b48_q2`，仅将 GPU 队列改为 2，TPOT 33.939ms，服务端 TPOT 34.639ms，单卡 TPM 18017.7。
- `k3_slots32_b48`，将专家槽位表预转换为 int32，TPOT 33.926ms，服务端 TPOT 34.767ms，单卡 TPM 18034.1。该代码实验没有收益，未合入 `mapped`。
- 现有最高吞吐仍是 `k3_map64` 的 256x4，客户端 TPOT 36.842ms，服务端 TPOT 37.576ms，单卡 TPM 24590.7。
- 256 并发的最低客户端 TPOT 是 `k3_b32_256` 的 30.256ms，单卡 TPM 15050.0。没有任何有效档位同时达到 TPOT 小于 25ms 和单卡 TPM 大于 18000。

本轮修正了一个实验配置问题。临时计划曾把覆盖目录写成不存在的 `map64`，触发严格的标准 VL 校验并提前退出，随后已改回已验证的 `mapped`。`tune.py` 的图捕获尺寸也已改为跟随实际批大小。D576 分块内核实验没有带来提升，且在收尾时出现过引擎退出，因此保留原实现。资源守护截止时间延长到 2026-12-27 08:00 东八区，结束时应确认服务进程、端口和显存均已释放。


## 2026-12-28 复核 44 并发长测

[五档明细](runs/k3_tile8/long_metrics.csv) 和 [440 条请求](runs/k3_tile8/c44x10/requests.csv) 由 detail_tile8.py 从原始 bench.json 导出。客户端并发上限为 44，完成一条后补一条。440 条请求耗时 277.52492 秒，整机 1.58544 RPS，输出 1709.11 tok/s，单卡 6409.15 TPM。RPS 按整轮时间计算。客户端 TPOT 按首个到末个非空文本块的时间差除以 1077 计算。均值 24.99447 ms，按升序第 418 条得到 P95 为 25.30568 ms。服务端均值 25.20235 ms。

节点检查见 logs/health_1228.log。容器内 rocminfo 无法打开 /dev/kfd，未开始新一轮推理。place_low.py 在历史计数上比较专家布局。小批次下 32 行分块的每层最忙卡平均分块数下降约 1% 至 2%，16 行分块结果不一致，大批次退化。tiles_low.json 仅为候选，未替换原配置，不能据此推断 TPOT 收益。

修复 bench_native.py、bench_native32.py 和 bench_block16.py 的 KV 长度小于随机索引范围的问题。旧的三项内核计时不作为性能依据。整机服务未调用这三个测试脚本。
