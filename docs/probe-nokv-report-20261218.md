# Hidden MTP 头去独立 KV 层探针（2026-12-18）

用户提议：不维护 blk40 独立 KV 全量扫，改读上个 token 主模型刚用过的 KV
（selection 复用）+ RNN 类 state + 刚生成的若干 KV。
零训练探针，r2 FT 头，tiered+split pool262144 parallel4，32k prompt
（held_eng_code + b1_wikiA）各生成 1024 greedy，short128 hash 全一致。
RoboRun td99 全程争用（ms/轮 ~17 vs 干净 ~10.2），只看相对值；
base-base 两轮 acceptance 0.802 vs 0.728，轨迹噪声带很宽，单轮数字不定量。

| 变体 | acceptance 聚合 | mean_len | ms/轮 | draft ms/轮 | prompt_ms eng/wiki |
|---|---|---|---|---|---|
| base512 | 0.802 | 2.607 | 16.60 | 1.999 | 10116/9215 |
| recent256（sink+recent，无 indexer） | 0.663 | 2.330 | 16.79 | 2.030 | 8716/8295 |
| recent128 | 0.710 | 2.425 | 17.60 | 2.012 | 8763/8075 |
| recent64 | 0.753 | 2.509 | 17.22 | 2.373 | 9105/8230 |
| pert50（半数 selection 移位，复用代理） | 0.764 | 2.532 | 17.23 | 2.064 | 8933/8192 |
| cap64（indexer top64） | 0.793 | 2.589 | 16.80 | 1.978 | 8823/8060 |
| base512b | 0.728 | 2.459 | 17.00 | 2.047 | 9019/8212 |

## 读数

- **draft 时间对 selection 完全不敏感**（与 2026-12-17 budget probe 一致，
  且 head 模式 blk40 只跑一步）：recent256/cap64/pert50 draft ms 与 base
  同为 ~2.0ms/轮。indexer 全量扫 + FA 行数 + fill 在 32k 下测不出成本；
  draft 成本在 eh_proj/FFN/lm_head/MLP 头 + launch + 同步。
- **acceptance**：cap64 与 base 同档；pert50（~50% selection 重叠，代理
  主模型 selection 复用，实测 draft-main overlap 0.43-0.48）在 base 噪声带内，
  不灾难；recent256 聚合掉到 0.663，主要 wiki 0.516（eng 0.860 守住），
  纯 recent+sink 对远距离语义不够，RNN state 必须补回这块。
- **结构约束**：selection 复用不能去 KV——主模型 KV 是各 QSA 层自己的
  K/V 投影，blk40 读不了主模型 KV 行；复用 selection 仍要维护 blk40
  全量 KV 存储，只省 indexer 扫（测不出）。真去 KV 只能 recent ring
  （sink+最近 1024 行）+ RNN state 训练版。
- **收益上限**：decode ~0（draft ms 不降）；VRAM 省 draft context
  ~49MiB（pool262k）+ compute 里 indexer 部分（draft compute 292MiB
  的一部分）；prefill 省 draft catch-up（prompt_ms 各变体比 base 低
  ~0.5-1.4s 但 base-base 本身差 ~1s，未隔离测量）。

## 立项建议

**不立项训练 RNN state 版**：decode 收益上限测不出，acceptance 风险在
wiki 类远距离语义，训练+状态管理（seq 编辑/回滚/多 slot）成本高。
若目标转 prefill/VRAM，先隔离测 draft catch-up 占 prompt_ms 比例再判；
cap64 可作零成本配置留档（省 fill 流量，不省时间）。

Patch 先 commit 后验：fork qwen4-special 6bceb4f2（v1，timing guard
错位构建失败）→ v2 修正版与本报告一并 commit。production 已恢复
health ok，WSL repo clean，未动 RoboRun/Ariad/upstream。
