# HY4 单卡 12000 TPM 试验

预约开始时间为北京时间 2026-12-29 00:30。启动前不查询设备。使用原 16 卡容器、原样本及 `../target9k` 的 sgate 基线。实验保留全部 2048 个稀疏注意力键，分块内核覆盖上限从 32 提至 48 个查询行。先测每组 10 个序列，随后比较奇数批分片、每组 12 个序列、专家映射与硬件队列数。

在独立、可写的 Linux 实验副本中，从本目录运行 `python3 prepare.py` 一次，确保 `../payloads/ready` 可用。复现 12 月 29 日扩展队列时，在首次启动前依次运行以下命令。

```bash
python3 build_odd.py
python3 build_diag.py
cp plan_run.json plan.json
```

`odd40` 将每组 9 个请求的索引分为两组各 5 个，合并时丢弃重复的边界请求。用 `slot72x3` 与 `wide40` 比较。`diag_wide` 在全局 rank 0 记录各层时间，运行 `python3 ../target9k/read_ticks.py wide_ticks` 查看。诊断轮不参与达标判定。

启动时执行 `python3 -u start_at.py`。控制器使用独占锁，等待 16 张卡空闲后启动服务。控制器不会停止其他容器。日志位于 `logs/`，逐请求数据位于 `runs/`。生成 `all.csv` 和 `long_pass.csv` 用 `python3 report.py`。

输入 122112、输出 1078。短测筛选后，按吞吐最高的延迟合格档做十波长测。长度与成功数、服务端完成数、抢占和 DFly 接受长度校验通过，且客户端 mean TPOT 严格小于 25 ms、单卡输出 TPM 至少 12000 才写入 `confirmed.json`。首轮达标即释放本任务资源。队列跑完后控制器等待新计划，追加配置时原子替换 `plan.json`。手动停止用 `touch STOP`。
