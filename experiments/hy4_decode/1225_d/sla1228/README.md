# HY4-Channel 独立 D 端低延迟测试

固定 122112 输入、1078 输出。DecodeBenchConnector 使用 kv_both、startup_fill=true，DFly 用 3 个候选和合成接受长度 4。单机 16 卡，TP1、DP16、EP16。数据集与上级目录相同，使用预填充 KV，不衡量 P 端或真实 KV 传输。

客户端以每个请求首末非空流式文本到达时间差除以 1077，求算术均值。未舍入均值 ≤ 25 ms 才计入延迟达标，P95 用最近秩。服务端指标另列。要求全部请求长度正确、无失败、无抢占、服务端请求增量对应、实际平均接受长度与 4 相差小于 0.05。RPS 用成功数除以整轮秒数，单卡输出 TPM 为 RPS × 1078 × 60 ÷ 16。完整目标还要求单卡输出 TPM 大于 18000。

- tile_control 复用上级目录 mapm16_p32 和 tiles.json，8 API 进程，最多每卡 8 序列。首轮尝试列表由 plan.json 和 runs/tile_control/extra_tiers.json 共同指定。
- low4_row16 使用 tiles_low.json、4 API 进程、每卡最多 4 序列。build16.sh 从上级目录中已有的 mapm16_p32 复制到 row16，将稀疏注意力的分块切换点从 12 行改为 16 行。组合变化只能用于比较整体配置。
- 档位 slot 表示完成请求后原 DP rank 就地补位，其他档位按请求序号轮询。x1 是预热，x3 是筛选，x10 是长测。auto 用短测结果选长测并发。
- 本次目录内 payloads 和 mapm16_p32 在容器中链接到上级目录同名资源。lease.py 控制本轮运行时限。运行 python3 report.py 校验逐请求数据并导出 all.csv 和 long_pass.csv。long_pass.csv 仅包括延迟合格的长测，最后一列说明是否也满足 TPM。

延迟仅按客户端 mean TPOT 判断，P95 与服务端均值不参与筛选。followup.json 指定追加实测档位，重复测试可用 rep_ 前缀。

## 12 月 28 日实测记录

固定每卡并发后，tile_control 的 44 并发长测为 24.92065 ms、6417.36 单卡 TPM。low4_row16 的 48 并发长测为 24.98764 ms、6947.65 单卡 TPM。DFly 平均接受长度 3.98893。后者相较 12 月 26 日 44 并发的 6409.15 单卡 TPM 高 8.40%。每次复测独立判断，具体记录见 all.csv。
- low4_q2 沿用 low4_row16，仅将 GPU_MAX_HW_QUEUES 从 4 改为 2。repeat 表示首轮长测合格时复测同档，超限时并发减 2 并测两轮。

## HCU 启动能力校验

在新进程中执行 python3 start_probe.py base、python3 start_probe.py unset、python3 start_probe.py nopcp。三个进程均未设置 HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS。预检重用本轮真实启动参数，进入 vLLM 的 create_engine_config 后检查角色，不启动第二套服务。

| REQUIRED_CAPABILITIES | 启动配置检查 | 日志 |
|---|---|---|
| hy4-ct-w4a8,hy4-vl,hy4-dfly,hy4-pcp-dfly | HCUDFlySpeculativeConfig、DecodeBenchConnector，角色 decode，原服务成功处理请求 | logs/probe_base.log |
| 整行移除且未继承变量 | SpeculativeConfig.method 拒绝 dfly | logs/probe_unset.log |
| 仅移除 hy4-pcp-dfly | HY4 PD requires explicit hy4-pcp-dfly capability | logs/probe_nopcp.log |

插件读取 requested_capabilities。hy4_dfly_activation.py 在未选择 DFly 时跳过注册，models/hy4_standard/pd_runtime.py 在存在 KV 连接器时调用 require_active()。现有启动脚本保留原四项，未逐个验证其余两项是否可省。配置预检和双队列首轮 48 并发长测有时间重叠，未启动额外推理服务。

2026-12-28 11:08 实际调用原始 vllm serve 命令。verify_no_caps.py 仅删除能力列表并清理同名继承值，在未设置同等扩展变量的容器中复现 SpeculativeConfig.method 拒绝 dfly 的错误，详见 logs/serve_without_caps.log 和 logs/verify_no_caps.log。

tile_seq3 与 tile_control 沿用相同的算子、专家映射及 8 个 API 进程，单卡序列数上限从 8 降到 3，最大批次从 32 降到 12，各档位采用固定每卡并发。每个并发跑两轮长测，按轮独立判定。

## 最终复核

本轮去掉 4 次预热后共计 37 轮、12069 个请求，零失败、零抢占。24 轮长测中 7 轮通过客户端延迟门槛，没有同时满足单卡输出 TPM 大于 18000 的结果。单轮最高 6947.65 TPM，48 并发复测 25.35744 ms 超限。按每轮都合格筛选，同配置两轮长测吞吐最高的是 tile_seq3 的 40 并发，均值 24.98589 和 24.95779 ms，单卡 5831.03 和 5840.06 TPM。low4_q2 的 36 并发两轮为 24.81703 和 24.82808 ms，余量较大。

运行 python3 repeats.py 按服务配置、并发数和是否固定每卡并发汇总重复长测。repeats.csv 的最后一列表示每次客户端均值都合格。合格结果以每轮原始值独立筛选，不能保证下次也通过。
