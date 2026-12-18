# Draft 每轮开销实测拆分（2026-12-18）

r2 FT hidden-only 头，tiered+split，parallel4，greedy seed42。
32k = held_eng_code+b1_wikiA 各 1024 tok；128k/256k = eng_code 131376/259911 tok prompt，
生成 1024/512。插桩：speculative.cpp sub-timer（steady_clock）+ NVTX（nvtx3.hpp）；
nsys 2025.5.2 `--trace=cuda,nvtx`。RoboRun td99 eval_q99 全程在跑（CPU 112–139%，
GPU 快照 6–9%），争用比去 KV 探针时轻：探针 draft ~2.0ms/轮，本轮同配置稳态
**1.24ms/轮**——2.0 主要是争用污染，下表为本轮实测（最后 128-call 区间均值）。

## 构成表（ms/轮，wall）

| 项 | 32k pool262k | 128k pool262k | 32k pool1M | 128k pool1M | 256k pool1M | 方法 |
|---|---|---|---|---|---|---|
| draft 合计 | **1.235** | 1.458 | 1.328 | 1.608 | 1.975 | tm_guard |
| s0_proc（blk40 llama_process） | 0.338 | 0.465 | 0.372 | 0.524 | 0.726 | sub-timer |
| s0_sync（get_nextn 同步+cur0 拷贝） | 0.314 | 0.342 | 0.314 | 0.366 | 0.412 | sub-timer |
| s1_proc（MLP+lm_head llama_process） | 0.160 | 0.212 | 0.217 | 0.258 | 0.366 | sub-timer |
| s1_sync（2×get_nextn 同步） | 0.410 | 0.424 | 0.409 | 0.445 | 0.457 | sub-timer |
| process（catch-up blk40，3 tok） | 0.461 | 0.614 | 0.971* | 0.652 | 0.888 | tm_guard |
| accept | 0.025 | ~0.02 | ~0.02 | ~0.02 | ~0.02 | sub-timer |

*32k pool1M process 区间值异常高（累计 0.93），疑争用/首轮 graph 重捕获，未复测。
对照（32k）：关 tiered draft 1.078（s0_proc 0.289）；cap64 draft 1.173；
base 无头 draft 1.609（两步 blk40 proc 合计 0.513 + sample/sync 1.077）；
关 CUDA graphs draft 1.842（s0_proc 0.847、s1_proc 0.304）。

## GPU kernel 构成（nsys，kernel 完整窗口）

CUPTI activity 在稳态 decode 大量丢弃（flush-interval/delay 均未解决），kernel
拆分取 kernel 完整的窗口（32k 1 窗、128k pool1M 6 窗，均为 graph 捕获轮）+
同 shape kernel 全捕获聚合。draft 共 **103 kernel/轮**（s0 blk40 69 + s1 34），
kernel 时长合计 **258µs@32k / 290µs@128k**，GPU busy ~374µs vs draft wall
1258µs——**约 70% 时间 GPU 在等**（launch/同步/拷贝等待）。

| kernel 项 | 32k µs/轮 | 128k pool1M µs/轮 | 备注 |
|---|---|---|---|
| tiered_cache_fill_misses（fill） | 54（grid288 聚合 n=14；窗口值 73.5） | 67（grid288 n=8；窗口 72.8） | miss list 容量 2304 条；process 3 tok grid864：86→95µs |
| mul_mat_vec_q 合计 13 个（eh_proj/QKV/O/FFN/lm_head/MLP） | 42 | 48 | lm_head（grid6144，2 行）单独 ~16µs 聚合；MLP up/down 各 ~4µs 量级（按 grid 归属，非逐个实测） |
| lightning_indexer（pooled 全扫） | 3.5（grid133） | 7.3（grid514–518） | 128k 仍个位数 µs |
| flash_attn_ext + fixup（2051 行） | 5.9+2.6 | 7.4+2.6 | selection 固定行数，基本不随 ctx 涨 |
| tiered_cache_resolve_sa | 6.6 | 7.0 | |
| top_k 链（radix select/histogram/rows） | ~30 | ~28 | indexer top-k + lm_head argmax |
| 其余小 kernel（norm/rope/quantize/scatter…） | ~95 | ~110 | 每个 0.7–5µs，launch 形状主导 |

fill miss 量：live miss 行数**未测出**（LLAMA_KV_TIERED_CACHE_STATS 的 INFO 行
未打印，只有 overflow WARN；mode2 SA fill 无 timing 插桩）。已知容量：draft
miss list 2304 条、process 6912 条；staging 行 544B（170MiB/40 层/8192 行推导），
容量字节上限 ~1.25MB/轮。fill kernel 本身 54→67µs（32k→128k）是实测的
cache-miss 搬运成本——真实存在但只占 draft wall 的 ~5%，不是 2ms 的主项；
indexer 扫+FA+resolve 合计 ~19µs@32k、~24µs@128k。去 KV 探针「测不出」与此一致：
这三项合计 <0.1ms，消融差被争用噪声盖住。

## launch / 同步 / 拷贝（nsys runtime，239 窗口稳态均值）

- 同步：**cudaStreamSynchronize 7 次/draft、5 次/process**，draft 内同步等待
  合计 772µs/轮（nsys 口径，含等 GPU 干活）。get_nextn_ith 每次全 stream 同步：
  s0 1 次、s1 2 次（第二次纯等待），其余来自 llama_process 内部输出拷贝路径。
- launch：cudaGraphLaunch 2 次/draft（API 42µs，nsys 膨胀）；关 graphs 对照
  s0_proc+s1_proc 涨 0.65ms——graph 已把 launch 成本压掉大半，剩余 proc 时间
  是 graph launch + memcpyAsync 发射（19 次/draft，96µs API）+ 内部同步等待。
- **logits D2H 是大头**：step0 假 logits 993,280B + step1 logits 1,986,560B
  = **2.98MB/轮**（vocab 248,320 f32，output=true 触发框架全量拷贝，尽管
  argmax id 已打包进 h_nextn）。memcpy GPU 时间 16.6+32.4=49µs，但它串在
  同步点上，s1_sync 410µs、s0_sync 314µs 的等待大半与之相关。
  h_nextn D2H 另有 32,768+65,536B。H2D 输入拷贝 ~0.24MB/轮（128k pool1M
  出现 529KB 级 mask/score 相关拷贝，0.33 次/轮）。
- CPU 侧：process 0.46ms（decode 发射 ~0.31 + fetch 0.05 + 余量），
  accept 0.025ms（中位 0.8µs，偶发 fetch 拉高均值），sample 仅 base 路径有
  （1.08ms/2 步，含 logits D2H+同步）。

## 长上下文涨幅归因

draft 1.235（32k）→1.458（128k pool262k）→1.608（128k pool1M）→1.975（256k pool1M）。
涨幅集中在 s0_proc（0.338→0.726）。kernel 实测涨幅只解释小部分：fill +13µs、
indexer +3.8µs、FA +1.5µs（32k→128k）。其余是 pool 相关拷贝（mask/score 张量
随 pool 涨，128k pool1M H2D 出现 529KB 级拷贝）+ 同步等待放大 + 争用方差，
逐项未完全隔离——这是本轮测不出的部分，上限即 s0_proc 涨幅 0.19ms（32k→128k pool1M）。

## 可压空间（按收益排序）

1. **消 logits D2H**：head 模式两步 output=false（id 已在 h_nextn 打包），
   省 2.98MB/轮拷贝及其同步等待，预期 s0_sync+s1_sync 合计省 0.3–0.5ms
   （上限 0.72ms）。v3 D2H patch 方向即此，但 32k prefill abort 未修。
2. **cur0 不回 CPU**：step0→step1 在 device 上接续（embd 输入走 device row），
   消 s0_sync 整段 0.31ms 中的同步等待（与 1 部分重叠）。
3. s1 两次 get_nextn 合并为一次：省 1 次纯等待同步，量级 ~0.05–0.1ms。
4. cap64：实测省 0.06ms（acceptance 影响见去 KV 探针）。
5. fill/indexer/FA 本身：合计上限 ~0.08ms，优化 fill 搬运最多省 ~0.05ms，
   不值得为 draft 单独做；长 ctx 下 fill 涨幅亦缓（54→67µs）。

## 纪律与状态

- 先 commit 后验：fork qwen4-special 9a2ebe36（插桩）→fd3124c8（锚点修）→
  05bb0ef9（长上下文）→9cb3861f→7a07177d→f5c73687（nsys 捕获方式），
  本报告随后 commit。
- 每轮实验 trap 自动 revert+rebuild+恢复 production；最终 production health ok，
  WSL repo clean @630d9923e。未动 RoboRun/Ariad/upstream。
- 构建失败 1 次（锚点撞 eagle3/variant B）、nsys duration 杀进程 1 次，均自动恢复。
