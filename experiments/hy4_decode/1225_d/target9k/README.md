# HY4-Channel 独立 Decode 压测

服务器 10.41.101.126，容器 xiabo_vllm_1221，工作目录 /home/shantf/hy4_test/xiabo/033/1225_d/target9k。单机 16 卡，模型 /model_copy/Hy4-Channel-INT4-w4a8。

## 双指标通过的配置

复测使用 sgate，档位 64x10，首轮 640 请求达到验收目标。第二轮客户端 mean TPOT 25.27481 ms，单卡 9211.20 TPM，超出延迟上限。记录单轮达标，不代表持续稳定达标。P95 仅供参考。原始数据和指标快照见 runs/sgate_confirm64x10_1 与 runs/sgate_confirm64x10_2。confirmed.csv 仅列首轮验收结果，all.csv 包含两轮。后续固定补位长测已中止，不计入结果。完整变更文件见本地 source/sgate，重建需保留 ltplans、tiles.json 及 sgate_full.patch。

| 轮次 | 完成请求 | 总时长 (s) | 客户端 mean TPOT (ms) | P95 (ms) | 输出 tok/s | RPS | 单卡 TPM |
|---|---|---|---|---|---|---|---|
| 1 | 640 | 276.45147 | 24.89101 | 25.48135 | 2495.62790 | 2.31505 | 9358.60462 |

## 验收口径

- 全部请求均需回报 122112 个输入 token 和 1078 个输出 token。客户端用首、末非空文本块到达时间差除以 1077，逐请求求算术平均。未舍入的 mean TPOT 必须严格小于 25 ms。P95 取最近秩，服务端指标单列。
- RPS 为成功数除以整轮墙钟时间，包含首字和收尾。输出吞吐为 RPS × 1078，单卡输出 TPM 为输出吞吐 × 60 ÷ 16，目标至少 9000。全机对应至少 2400 输出 tok/s。单轮需无失败、无抢占、服务端完成数一致，DFly 平均接受长度与 4 相差小于 0.05。
- DecodeBenchConnector 使用 kv_both 和 startup_fill=true，启动时填充模拟 KV。DFly K=3，synthetic_acceptance_length=4.0。测试不含真实 P 端、网络 KV 传输或真实推测命中率评估。未做端到端模型精度评测。
- 输入沿用上级目录 payloads 的正式版样本，公共前缀 115984，每条后缀 6128。640 次请求取 609 个不同输入并循环复用前 31 条。客户端温度 0.9，seed 0，ignore_eos=true。使用本机流式 completions 接口和并发上限，无固定发压 RPS。
- 64x10 表示客户端并发 64、640 次请求，按序号轮询 DP 组。slot64x10 则按已完成请求的 DP 组补位。x1 用于预热，x3 用于筛选，x10 用于复核。各轮在同一服务进程上连续运行，每轮独立计时。diag_ 前缀表示插桩试验。

## 调整与复现

fastmla 使用 TP2 DP8 EP16，8 个 API 进程，每组最多 8 序列、32 个批处理 token。保留 2048 个稀疏注意力键，使用 32 个本地查询头。均匀解码时两张卡分摊索引计算。MoE 层间使用序列并行、reduce-scatter 和 all-gather。开启 DFly 图回放，调整注意力分块与合并顺序，专家映射 tiles.json，GPU_MAX_HW_QUEUES=2。保留原四项 HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES。

每个 *_full.patch 从容器原始安装包生成，restore.sh 在新目录打补丁。*_hashes.json 记录变更后的文件摘要，logs/pack_*.log 记录临时重建校验。无 full 后缀的同名补丁基于 row16。其余试验脚本和补丁按 plan.json 命名，仅 runs 里有实测数据的档位计入报告。

以下命令供重新获得空闲节点后手动复测。使用同一容器及工作目录，保留 payloads 到 ../payloads 的链接。若已经存在对应代码目录，跳过重建。前台启动脚本使用 runs 中保存的参数，结束后手动停止前台服务。tune.py 和 lease.py 只用于当次自动试验。

```bash
cd /home/shantf/hy4_test/xiabo/033/1225_d/target9k
test -d sgate || bash restore.sh sgate
bash serve_sgate.sh
```

在同一容器另一个终端进入上面的目录，等服务就绪后运行。

```bash
python3 sweep.py --manual 16x1 64x3 slot64x3 64x10 rep_64x10
python3 report.py
```

all.csv 保留所有已完成档位，long_pass.csv 仅筛选长测延迟，最后一列表示双指标判定。runs 下按配置和档位保存逐请求 bench.json、指标快照及 summary.json。服务记录见 runs/配置/service.json，启动参数见同目录 env.json。

swapped 在 fastmla 基础上保留专家映射与双队列，交换激活量化网格的行与专家维度，行并行度设为 48。调整 MLA 的 K、V 权重布局，使用 ltplans/gfx938_64 内通过离线逐项比对且没有变慢的 INT8 计划。激活量化在五组负载分布上输出和缩放因子一致，矩阵布局在 32 行测试中结果一致，小批量存在 BF16 舍入差异。详见 logs/swap.log、logs/bmm1.log、logs/tuneproj.log。

schain 在 swapped 上将相邻 MoE 层间的 iHC 后处理、下层前处理和均方根归一化合并，使用 2048 分块。合并 QKV A 和 elementwise gate 的 INT8 投影，首次运行比对两路原始输出。logs/d_20261228_153455.log 记录了 1312 次验证。logs/checkchain.log 记录融合算子在六个批量下的相对误差。该配置额外持有合并权重，GPU KV 容量约 30.25 万 token，原 swapped 约 36.46 万。使用公共前缀时可覆盖本次每个 DP 组的 8 条并发请求。

sgate 在 schain 基础上融合 BF16 sigmoid 和乘法，非图捕获路径直接使用 MLA 输出。六组形状对照见 logs/gate.log。服务使用 --prefill-schedule-interval 4，此参数控制预填充调度。DecodeBenchConnector 通常只剩最后一个 token 需要计算，可能跳过该调度限制，因此不能将提升归因于此参数。客户端持续补位，首字等待计入整轮耗时。
