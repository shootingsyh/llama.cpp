# D2H v3fix 后 draft 每轮开销重测（2026-12-18）

r2 FT hidden-only 头（headA_r2_ft.bin），tiered+split，pool262k，parallel4，greedy seed42。
同 session A/B/A：v3fix → v1（logits D2H 在）→ v3fix，两臂同为 probe-nokv-combined 树
（timing+probe env 关）+ edit_spec sub-timer，v3fix 臂叠 edit_v3fix_delta.py（03956e53 语义，
与真 v3+fix 树 diff 除 probe/timing/注释外无差）。32k = bench.py（eng_code+wikiA 各生成 1024），
128k = bench2（eng_code 131376 tok prompt 生成 1024），nsys 32k bench2。构成取累计 timing 行
区间差分（跳 short128/warmup）。RoboRun eval_q99 全程在跑（CPU 113–246%），相对比较；
v1 臂 32k s0_proc 被争用抬高（见下），基线对照与同 session 对照并列。

## 构成表（ms/轮，wall）

### 32k pool262k

| 项 | 基线 v1（10:15） | 本轮 v1 | v3fix a | v3fix b | v3fix−基线 |
|---|---|---|---|---|---|
| draft 合计 | 1.235 | 1.338 | 1.144 | 1.148 | **−0.09** |
| s0_proc | 0.338 | 0.443* | 0.299 | 0.304 | −0.04 |
| s0_sync | 0.314 | 0.310 | 0.293 | 0.295 | −0.02 |
| s1_proc | 0.160 | 0.167 | 0.157 | 0.158 | −0.00 |
| s1_sync | 0.410 | 0.407 | 0.378 | 0.378 | −0.03 |
| process（catch-up） | 0.461 | 0.736* | 0.822 | 0.838 | **+0.37** |
| proc_decode | ~0.31 | 0.533* | 0.313 | 0.323 | ~0 |
| proc_fetch | ~0.05 | 0.123 | 0.427 | 0.432 | **+0.38** |
| draft+process | 1.696 | 2.074 | 1.966 | 1.986 | **+0.28** |

*v1 臂 32k 争用膨胀（s0_proc/proc_decode 远高于基线与 nsys 窗口值），同 session
draft 差 −0.19 含此膨胀；对基线差 −0.09 更可信。A/B 两次 v3fix 构成差 ≤0.016，漂移小。

### 128k pool262k（区间为最后 128-call）

| 项 | 基线 v1 | 本轮 v1 | v3fix a | v3fix b | v3fix−基线 |
|---|---|---|---|---|---|
| draft 合计 | 1.458 | 1.425 | 1.391 | 1.382 | **−0.07** |
| s0_proc | 0.465 | 0.436 | 0.432 | 0.445 | −0.03 |
| s0_sync | 0.342 | 0.351 | 0.336 | 0.326 | −0.01 |
| s1_proc | 0.212 | 0.203 | 0.217 | 0.204 | ~0 |
| s1_sync | 0.424 | 0.417 | 0.392 | 0.391 | −0.03 |
| process | 0.614 | 0.567 | 0.970 | 0.976 | **+0.36** |
| proc_fetch | — | 0.048 | 0.456 | 0.460 | **+0.41 vs v1** |
| draft+process | 2.072 | 1.992 | 2.361 | 2.358 | **+0.29** |

128k ms/轮同 session：v3fix 12.03/12.10 vs v1 11.80（mean_len 同 ~2.84）——
v3fix 在 128k 实际比 v1 慢，process fetch 涨幅盖过 draft 节省。

## D2H 是否真消：实测证据（nsys，32k 稳态 draft 窗口）

| 项 | v1（108 窗） | v3fix（86 窗） |
|---|---|---|
| draft memcpy 字节/轮 | 3,343,995 | **323,467** |
| 其中 kind=2（D2H）993,280B | 1.000/轮，17.0µs | **无** |
| 其中 kind=2 1,986,560B | 1.000/轮，32.7µs | **无** |
| draft memcpy GPU 时间 | 71.6µs/轮 | 18.9µs/轮 |
| cudaMemcpyAsync API | 19.1 次/轮，94.6µs | 16.1 次/轮，78.7µs |
| cudaStreamSynchronize | 7 次/轮，803.6µs | 7 次/轮，744.4µs |
| kernel 数/轮（完整窗口） | 103，kernel 合计 255µs | 102，251µs |

logits D2H 2.98MB/轮确实消干净（剩余 D2H 仅 h_nextn 32,768B×~1 + 65,536B 偶发）。
同步次数没变（7 次/draft），同步等待只降 59µs（nsys 口径，含膨胀）。

## 差额去向：0.16 vs 预期 0.3–0.5

三部分，量级相加闭合：

1. **预期本身高估（主因，约 0.2–0.4）**：基线预期假设 s0_sync+s1_sync 共 0.72ms
   「大半与 logits D2H 相关」。实测消 D2H 后 s0_sync+s1_sync 只降 0.05ms
   （0.724→0.672@32k，0.766→0.718@128k）。同步等待主体是等 graph pipeline
   drain（kernel 合计 ~255µs + launch/排队延迟），memcpy GPU 时间只有 49µs，
   且与 kernel 在同一 stream 上串行排队、并非额外叠加 0.3ms。加上 s0_proc
   少发拷贝省的 ~0.04，draft 总节省 0.07–0.09ms——这就是 D2H 的真实价。
2. **unmasked 副作用吃掉节省（约 +0.37/轮）**：v3 为让 output=false 行可读，
   把 ctx_dft nextn 改 unmasked。副作用落在 process catch-up 的 fetch 段：
   proc_fetch 0.05→0.43ms@32k、0.048→0.46@128k（vs 同 session v1）。
   nsys 实测：fetch 窗口内单次 cudaMemcpyAsync API 阻塞 413.9µs/轮
   （98,304B = 3 行 h_nextn D2H，GPU 时间仅 3.0µs），v1 同段 44.4µs；
   process 同步次数 5→4 次——catch-up graph 的 drain 在 v1 于 proc_decode
   内同步点付掉、fetch 只读已到 host 的行，unmasked 后 drain 转移到 fetch
   的阻塞拷贝上，且总 process wall 真涨（nsys process 窗口均值 591→862µs），
   不是纯归属转移。净 draft+process vs 基线 +0.28@32k / +0.29@128k。
3. **ABAB 的 −0.16 是对 base 不是对 v1**：base draft 1.609（两步 blk40+sample/sync），
   FT v3fix draft+process 1.97 vs base 约 2.07，差 −0.10 量级加 acceptance/mean_len
   收益，与 ABAB ms/轮 −0.16 闭合。相对 v1，v3fix 净收益被 fetch 抵消为负。

争用噪声：A/B 两次 v3fix draft 差 0.004、process 差 0.016，结论不靠噪声；
v1 臂 32k 膨胀只影响同 session draft 差的读数，已用基线对照校正。

## 下一可消项（按实测排序）

1. **修 process fetch 阻塞（回收上限 ~0.35–0.40ms/轮，最大项）**：fetch 只需
   verify_h 行供 accept 选 pending_h。可选路线：(a) accept 时才按 accepted 数
   懒读 1 行（dev_rows/get_nextn_rows 路径）；(b) 恢复 masked + 框架给 nextn 行
   独立于 logits 的 output 标记，使 draft 行可读而 catch-up 不走 unmasked；
   (c) catch-up 后显式 async 预取 + 事件同步，把 drain 与 accept/draft 发射重叠。
   目标 proc_fetch 回到 v1 的 0.05–0.12。
2. **cur0 不回 CPU**（step0→step1 device 接续）：s0_sync 0.29–0.34 为上限，
   但 graph drain 会转移到 s1_sync，净预期 0.05–0.15。
3. **s1 两次 get_nextn 合并**：s1_sync 0.38–0.39，第二次为纯等待同步；
   合并省一次同步往返，预期 0.02–0.05。
4. **cap64**：基线实测省 0.06（acceptance 影响见去 KV 探针）。
5. fill/indexer/FA：合计上限 ~0.08，不值得为 draft 单独做（同基线结论）。

## 纪律与状态

- 先 commit 后验：fork qwen4-special a8d69337 → e6983b28（delta+runner）→
  9dea3314（inp_out_ids 锚点修 graph_mtp 作用域）→ b22eb601（masked 锚点修
  MTP constructor 处；首轮 A/B/A v3fix 臂因此 draft 未生效、数据作废）→
  4ad54824/31c4d63e（runner invalid-nextn sanity 计数），本报告随后 commit。
  权重 bin 不进 git。
- 每臂 trap 自动 revert+rebuild+恢复 production；最终 production health
  {"status":"ok"}，WSL repo clean @630d9923e。未动 RoboRun/Ariad/upstream。
- 构建失败 1 次（锚点撞主 graph 同名行）、draft 未生效 1 轮（masked 锚点撞
  EAGLE3 同名行，invalid-nextn 计数后加为 sanity 门），均自动恢复。
