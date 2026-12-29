

# HY4-Channel 单卡 15000 输出 TPM

在原 16 卡容器的独立目录中使用 `python3 rebuild15.py` 从 `../target12k/validated.tar.gz` 重建上次达标的 pages44。沿用 `../payloads` 的原始请求。执行 `python3 -u start_at.py >logs/controller.log 2>&1` 启动唯一控制器，服务只在显存和端口空闲时启动。运行前请核实当前节点可用。创建 STOP 文件可终止本目录的实验。原 target12k 无须重新启动。

固定 122112/1078、DecodeBenchConnector kv_both 和 startup_fill、DFly K3 合成接受长度 4、TP2 DP8 EP16。按全部请求的客户端 mean TPOT 严格小于 25 ms、单卡输出 TPM 至少 15000、十波全部成功、零抢占判定。880 请求的旧基线为 24.93321 ms 和 12683.00 TPM。单卡吞吐按成功请求数乘以 1078 和 60，再除以总秒数和 16。正式验收还会从逐请求数据复算长度、计时并核对累计命中，P95 只记录。

wide56.patch 扩展 D576、词表投影和 Q BMM 的可用形状。先测每个 DP 组 13 或 14 条序列，对应 104 和 112 并发。第二轮启动前运行 tune56.py，单卡独立测试 52、56 行 INT8 投影。仅接受结果完全一致且中位耗时低于基线 98% 的配置。diag_profile52 记录各卡阶段时间和专家负载，用 python3 read52.py 汇总，不纳入验收。tune_hipc52.py 在后续服务启动之前筛选调度参数，候选文件不会自动应用到服务中。

日志在 logs，原始数据在 runs。运行 python3 report.py 复算结果。首轮满足目标后控制器会释放服务，接着运行 python3 finalize15.py 为该轮打包。12 月 29 日已通过独立目录重建校验和 12 项离线验收边界检查。