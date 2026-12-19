# Prefill chunk 大小与 tiered overflow（2026-12-18）

问题：默认 16 组 chunk + temp staging 时 eng_code32 同配置两跑 hash/acceptance
分叉（divergence-report-20261218）。用户定 chunk 变小，测 4/8 组；后加一档
chunk16 + overflow 扩到 24624 行对照。选 overflow 归零且 prefill 代价小的设默认。

配置：r2 FT 头（LLAMA_MTP_HEAD_FILE=~/hidden-mtp/headA_r2_ft.bin），tiered+split，
queue 默认开，pool262144 parallel4，eng_code held-out 32k（prompt_n=32815）×2048
greedy seed42，fresh server 每跑，GPU 独占（RoboRun 已停，启动前 util 0%），
production 停测后恢复 health ok。overflow 条数 = server log 中
"entries overflowed past the staging rows" 的 entries 求和（delta 汇报，decode 段
resolves 把 prefill 尾巴冲出）。

## 32k 对照（每档两跑）

| 档 | overflow 条数 | 两跑 hash | acceptance | prefill tok/s | decode tok/s | ms/轮 |
|---|---|---|---|---|---|---|
| 16 组（默认，temp，ovf49152） | 88 / 100 | e53d801d / 8133d118 异 | 0.874 / 0.912 | 5456 / 5459 | 272 / 285 | 10.10 / 9.92 |
| 8 组（temp） | 177 / 147 | 6929ff3c / a3c40c5a 异 | 0.900 / 0.816 | 4872 / 4876 | 277 / 261 | 10.10 / 10.08 |
| 4 组（layer cache，use_temp 门 chunk>4） | 258 / 197 | 551db2a9 / fe40003b 异 | 0.900 / 0.913 | 4779 / 4695 | 282 / 288 | 9.93 / 9.81 |
| 4 组强制 temp | 241 / 254 | 8a0cf266 / 8b083069 异 | 0.890 / 0.806 | 4029 / 3986 | 287 / 271 | 9.70 / 9.64 |
| 16 组 + OVF_ROWS=24624 | 100 / 120 | a6bf6682 / c9edf492 异 | 0.893 / 0.757 | 5606 / 5606 | 283 / 256 | 9.85 / 9.81 |
| 16 组 + slots+ovf=24624（OVF=16432，含 non-temp sizing fix） | 9112 / 10065 | 1b90672d / 0536fe60 异 | 0.904 / 0.858 | 5661 / 5631 | 282 / 274 | 9.96 / 9.93 |
| 32 组（诊断） | 0 / 0 | 6b35d084 / 01a60503 异* | 0.912 / 0.807 | 5874 / 5881 | 282 / 264 | 10.02 / 9.92 |
| 64 组（诊断） | 0 / 0 | e5cd805f / 9009bcfd 异* | 0.836 / 0.804 | 6449 / 6211 | 273 / 264 | 9.80 / 9.87 |
| 1 组强制 temp（诊断，单跑） | 0 | 3ccbb9f9 | 0.910 | 2533 | 276 | 10.22 |
| 2 组强制 temp（诊断，单跑） | 46 | 3f111129 | 0.779 | 3518 | 249 | 10.30 |

*32/64 两跑跨构建（第二跑带 sizing fix），hash 异不能单独归因；128k 见下。

## 根因修正：32k 的 overflow 不是容量溢出，是 resolve attempts 竞态耗尽

插桩分原因计数（clock 扩到 16，c_ge_kv / oi_past / attempts / SA 两项）：
16/8/4 组、OVF=24624 各档 overflow 全部为 attempts，oi_past=0、c_ge_kv=0。
账也对得上：32k prompt 的 distinct cells ≤32815 < temp 容量 8192+49152=57344，
容量溢出不可能。机制：resolve 每 entry 最多 128 次 attempt，duplicate entry
自旋等 winner 发布 slot/overflow row；winner 所在 block 未被调度时 loser 先把
128 次烧完，entry 读 zero sentinel。chunk 越小、resolve 次数越多、同一 cell
跨 chunk 重复 claim 越多，attempts 耗尽反而越多（8 组 > 16 组、4 组更多）；
扩 overflow 行数对 attempts 无效（OVF=24624 仍 100/120；现行默认 ovf 本就是
49152 > 24624）。slots+ovf=24624 则真容量不足（distinct 常 >24624），
oi_past 占绝大多数，overflow 涨到 ~9–10k。

128k 是另一回事：distinct 真超容量。chunk16 overflow 575015、32 组 4167269、
64 组 31148614（oi_past 为主）。大 chunk 在 32k 的 overflow 归零到 128k 不成立。

## 修法：resolve retry pass + chunk 8 组默认

attempts 耗尽的 entry 不再直接读 sentinel：第一遍标记 -(cell+2)，同 epoch
第二遍 resolve 只处理标记 entry（winner 已过 kernel 边界发布，pins/overflow
rows 仍有效，miss/overflow 计数继续）。oi_past/c_ge_kv 仍直接 sentinel 计数。

| retry 档 | overflow | 两跑 hash | acceptance | prefill tok/s | decode | ms/轮 |
|---|---|---|---|---|---|---|
| 16 组 + retry | 0 / 0 | 39478dd0 / 5a5bbac5 异 | 0.912 / 0.908 | 5498 / 5492 | 281 / 282 | 10.04 / 10.01 |
| **8 组 + retry** | **0 / 0** | **462ee0d7 / 462ee0d7 同** | **0.9001 / 0.9001** | 4934 / 4834 | 283 / 286 | 9.91 / 9.80 |
| 4 组 temp + retry | 0 / 0 | fd9aa934 / fd9aa934 同 | 0.7917 / 0.7917 | 4090 / 4146 | 256 / 259 | 10.12 / 9.98 |

128k（单跑）：16 组 + retry overflow 522649（容量）、prefill 4316；
**8 组 + retry overflow 0、prefill 3844、decode 253、ms/轮 11.12**；
4 组 + retry overflow 0、prefill 3294。

判定：默认改 **8 组**（temp staging 不变，ovf 默认 49152 不变）+ retry pass。
32k prefill 4884 均值 vs 16 组 5457，代价 -10.5%；128k 3844 vs 4316，-11%。
换来 32k/128k overflow 归零、32k 两跑逐事件一致（hash/draft_n/accepted 全同）。
16 组 + retry 虽 32k overflow 归零但 hash 仍分叉且 128k 容量溢出，不选；
4 组代价 -24.5% 且 acceptance 轨迹更低，不选；ovf 扩容档不归零，不选，
non-temp sizing fix（layer staging 扩到 enc_rows、non-temp ovf 改
max(ovf,cache)）随之不 shipped——它只在 ovf 扩容档才需要，且 layer staging
按 enc_rows 扩容约 +891MB VRAM（ovf49152 时），decode 路径 ovf=8192 已够
（SA oi_past 全程 0）。

注：retry 档构建带 reasons 插桩 + sizing fix + temp-force（chunk8 不受
temp-force 影响）；committed 代码只含 chunk8 默认 + retry + 注释/bound 更新，
验证段见 progress.md 同日条。

## 先 commit 后验

fork qwen4-special b6bbbb42 → **f6ca1b5a**（chunk8 默认 + retry pass +
注释/bound + 本报告/脚本，Git Data API）。上机验证 committed 代码（patch 栈 +
edit_default8 + edit_retry_final，无 reasons/sizing/temp-force，无 chunk/ovf env，
即新默认）：eng_code32 三跑 overflow 0/0/0、hash 全同 462ee0d7（与 c8retry
同）、acceptance 0.9001、draft 1462/1316、prefill 4787/4881/5069 tok/s、
decode 285/279/283、ms/轮 9.83/10.04/9.88；eng_code128 单跑 overflow 0、
hash b50dc529（与 c8retry_128 同）、prefill 3868、decode 266、ms/轮 10.58。
收尾 production health ok、18081 无残留、WSL repo clean @630d9923e
（revert+rebuild）。未动 RoboRun/Ariad/upstream，production 未部署此默认
（master build、无 tiered env）。
