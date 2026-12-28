# HY4-Channel 独立 Decode 优化

本分支从 `v0.33.0`（`fb328d1`）创建，记录 2026-12-25 17:57 至 12-28 本次会话的优化。插件的角色判定和解码图检查已支持 `DecodeBenchConnector` 配合 `kv_both` 和 `startup_fill=true`。其余优化涉及容器版 vLLM、插件和适配器，需显式加载实验版本。

| 阶段 | 主要改动 | 并发 × 轮数 | 客户端 mean TPOT (ms) | 单卡输出 TPM |
| --- | --- | ---: | ---: | ---: |
| [首轮](1225_d/README.md) | DP16、DFly K3、分块调优 | 44 × 10 | 24.99447 | 6409.15 |
| [延迟筛选](1225_d/sla1228/) | row16 | 48 × 10 | 24.98764 | 6947.65 |
| [达标配置](1225_d/target9k/README.md) | TP2 DP8 EP16、稀疏索引分摊、MoE 通信与算子融合 | 64 × 10 | 24.89101 | 9358.60 |

16 卡，输入 122112，输出 1078，模拟 KV 和 DFly 接受长度 4。按客户端 mean TPOT 严格小于 25 ms、单卡至少 9000 TPM 判定。达标配置首轮 640 请求全部成功，RPS 2.31505。第二轮 mean TPOT 25.27481 ms，未通过。两轮[逐请求记录](1225_d/target9k/runs/)均已保留。

## 在原测试容器复现

使用 `xiabo_vllm_1221` 的原始安装包和相同的 16 卡环境。先将本目录复制到新的可写工作区，在其中执行下列命令。启动前核对 `serve_sgate.sh` 中的模型、网卡、IP 和设备编号。

```bash
cd 1225_d/target9k
ln -s /home/shantf/hy4_test/xiabo/033/1225_d/payloads payloads
bash restore.sh sgate
bash serve_sgate.sh
```

服务就绪后，在另一终端进入同一 `target9k` 目录执行 `python3 sweep.py --manual 16x1 64x3 slot64x3 64x10 rep_64x10`。640 个请求会用完 609 条输入，再复用前 31 条。

[完整补丁](1225_d/target9k/sgate_full.patch) 在新目录中修改三个包的副本，保留容器安装目录。按 [SHA-256 清单](1225_d/target9k/sgate_hashes.json) 可核对 31 个源码文件。其中 29 个在[插件与 vLLM 源码快照](1225_d/target9k/source/sgate/)，两个在同名分支的 `adapter-das/experiments/hy4_decode/1225_d/target9k/source/sgate/`。完整补丁可独立重建，不依赖另一个仓库。

历史目录还保留了筛选中未达标的变体。`mapped_noblock.patch` 和 `mapped_slots32.patch` 基于 `mapped`。旧自动调度脚本含原节点路径和时间限制。报告中引用的完整日志、请求样本和模型留在原环境，仓库仅保留关键校验日志及测试结果。
