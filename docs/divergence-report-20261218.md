# Acceptance 数值分叉根因（2026-12-18）

问题：同配置同 prompt 跑两次 acceptance 差很多（eng_code32 v1 曾 0.749 vs 0.904），
是哪个浮点差异翻转 argmax？

## 方法
插桩（先 commit fork qwen4-special aac41f63→54fb85db→45b123bc→2023f14f→c60fee2e）：
- draft 提议逐轮记录 tok + draft logits top1/top2 margin（v1 路径 logits 真实可读）
- verify 逐行记录 draft/sampled/top1 + top1/top2 margin + draft logit
  （common/sampling.cpp sample_and_accept_n，env LLAMA_VERIFY_TRACE）
- eng_code held-out 32k（prompt_n=32815）×2048 greedy seed42，r2 FT 头，
  tiered+split pool262144 parallel4，QUEUE_AHEAD=0，fresh server 每跑。
  GPU 独占（启动前 util 0%、无 RoboRun/eval 进程；production 停测后恢复 health ok）。

## 首分叉点：不是近平局翻转，是 prefill 已分叉
四跑 acceptance 0.7966/0.7683/0.8950/0.9027，hash 全异。
warmup+short128 段逐事件 bit-identical（1732 个 float 全等）。
eng 首轮（pos=32815）draft logits 已差数个单位：
- run1 d1=54802 dl1=18.742 dmargin=1.605；run2 d1=54802 dl1=14.255 dmargin=0.844；
  run3 d1=5175 dl1=14.626 dmargin=1.155；run4 d1=54802 dl1=18.417 dmargin=1.765
- 首 verify 行 top1：run1/4=54802（l1≈22.0/22.1），run2/3=1105（l1=15.08/17.17，
  margin 0.104/0.062）
margin 量级 0.06–1.8，不是 1e-3 级 argmax 近平局；是 32k prefill 产出的
pending_h/KV 状态本身每跑不同，首 token 起轨迹就分开，acceptance 随之飘。
（全程 draft margin <0.01 的轮次每跑仅 1–8 个，verify margin <0.01 仅 0–1 个，
近平局翻转不是主因。）

## 机制：tiered staging cache overflow 哨兵 + 原子抢槽竞态
对照（同 prompt 同插桩）：
| 配置 | 两跑 hash | acceptance | overflow 警告 |
|---|---|---|---|
| tiered+split 默认 cache8192 | 全异（4 跑） | 0.768–0.903 | 每跑 ~11 条，每条 1–31 entries |
| tiered+split OVF_ROWS=262144 | 异 | 0.913/0.803 | 仍 11 条 |
| tiered+split OVF_ROWS=1048576 | 异 | 0.784/0.800 | 仍 10 条 |
| split-only | 同（=tiered 关） | 0.8263/0.8263 | 0 |
| tiered 关 | 同 | 0.8263/0.8263 | 0 |
| tiered-only | 异 | 0.810/0.794 | 11 条 |
| tiered+split CACHE_ROWS=0 | 同 | 0.8887/0.8887 | 0 |
| tiered+split CACHE_ROWS=32768 + OVF=1M | 同 | 0.7858/0.7858 | 0 |

- 分叉源是 tiered staging cache，不是 split、不是 base kernel 归约顺序
  （tiered 关/split-only 逐事件完全一致）。
- 默认 cache_rows=8192 时 grouped prefill chunk distinct cells 超过
  slots+overflow staging，超出 entries 读 zero sentinel（已知 overflow 稀释）；
  哪些 entries 溢出由 resolve kernel 原子抢槽/采样 LRU 竞态决定，每跑不同
  → prefill attention 稀释位置不同 → hidden 差数个 logit 单位。
- 单调 OVF_ROWS 不够：overflow 还发生在非 temp 路径（ovf=cache_rows）；
  CACHE_ROWS=32768+OVF=1M 后 overflow 归零且两跑逐事件一致。
- 注意各确定性配置之间 hash 互异（off 0.8263 / nocache 0.8887 / bigcache 0.7858）：
  数值路径不同，但各自确定。bigcache acceptance 反而低，确定性≠更准；
  overflow 稀释的实际质量影响仍以 PPL 为准（此前 6.5001 vs 6.5004）。

## 结论
acceptance 轮间方差不是浮点近平局，也不是 graph 形状，而是 tiered cache
overflow 哨兵的竞态稀释。修法方向：prefill chunk distinct 上界内保证
slots+overflow 容量（或 overflow 时硬失败/回退小 chunk），而不是调 margin。
在此之前 acceptance 对比必须多 prompt 聚合，且单跑数字带 ±0.05 级轨迹噪声。

收尾：production health ok，WSL repo clean @630d9923e，未动 RoboRun/Ariad/upstream。
日志 WSL ~/hidden-mtp/logs/divergence*.log，trace ~/hidden-mtp/divergence/server_div_*.log。
