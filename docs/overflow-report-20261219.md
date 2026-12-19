# Tiered overflow 继续 debug：pins/epoch、256k、ovf sizing（2026-12-19）

接 chunk-size-report-20261218：8 组 + resolve retry pass 默认后，遗留两问：
128k 16 组 overflow 522649 与「单 chunk distinct 上界 32816」矛盾、疑 pins
跨 chunk 累积；256k 未测。r2 FT 头，tiered+split，queue 默认开，eng_code
held-out，greedy seed42，fresh server 每跑。RoboRun eval_q100 全程轻争用，
绝对速度污染、相对比较；production 停测后恢复 health ok。

## pins/epoch 作用域：不跨 chunk 累积

代码 `ggml/src/ggml-cuda/internal-ops.cu`：
- `ggml_cuda_internal_cache_resolve` 每次 resolve 先 launch
  `tiered_cache_epoch`：`clock[0]++`（epoch）、`clock[1]=0`（miss 计数）、
  `clock[7]=0`（overflow row 游标）。clock/age/cell_of_slot/slot_of_cell
  是 per-layer 表（`src/llama-kv-cache.cpp` build_tiered_fill 传 layer 表），
  temp staging K/V 对全层全 chunk 共享、逐 chunk 从 layer slots 拷贝。
- pin = `age[slot]==epoch`。hit 时 CAS age 到 epoch（或已是 epoch 且
  cell_of_slot 校验通过）；miss claim slot 后 `age=epoch`；overflow row
  claim 时 `age[s]=epoch` 且只在本 epoch 有效。sampled-LRU 只 claim
  `age<epoch` 的 slot（best_age 初值 epoch、取 a<best_age），pinned slot
  本 chunk 内不可被 evict。
- 释放无显式动作：下一 chunk/layer 的 resolve epoch+1，旧 pin 全部变
  stale、可 evict；overflow row 游标归零、行从头复用，旧 overflow 映射
  靠 age!=epoch 判 stale 后走 miss 重发。retry pass 同 epoch，不 bump，
  所以第一遍的 pins/overflow rows 对第二遍有效。
- 实测（resolve_stats 插桩，per resolve sync 读 clock+age）：同一 clock
  epoch 逐 resolve 递增（diag16_128 一层 126→1152），pinned_ovf 随 chunk
  涨落（1600→13085→7946→20923→…→33513）不单调累积，ovf_used 每 epoch
  从 0 计。pins 跨 chunk 累积不成立。

## 128k 16 组 522649 的机制账

上界算错了因子：16 组 = 16×8=128 token，每 token selection
top_k+kpool-1=2051 cells，distinct 上界 128×2052=262656（构造警告原文），
不是 16×2051=32816。容量 slots 8192 + ovf 49152 = 57344 远在上界内，
distinct 实测（diag16_128，n=294912 的 grouped resolve 11154 次）：
staged（pinned_slots+pinned_ovf）max 57343（slots 8191 + ovf 49152 全满）、
mean 25302、后四分之一 mean 35276；102 次 resolve 有 overflow，单次
overflow entries max 18780，stats 口径 overflow 合计 728289（warn 口径
511431，差为每 200 次 launch 才 flush 的尾巴；前次 522649 同量级，
竞态下逐跑不同）。最差 resolve ovf_used=67932=49152 成功行 + 18780
失败 claim，overflow entries 与失败 claim 数逐一相等：overflow row 按
distinct cell 去重（claim marker，duplicate hit winner 的行），但计数按
entry——未 staged 的 cell 每个 duplicate entry 各 claim 失败一次、各计
一条。live entries/resolve mean ~94k、staged mean 25k，重复因子 ~3.7，
故 distinct 只超出容量约数千，entries 就计到万级。结论：真容量溢出，
distinct 随上下文变长而涨（后段 staged mean 35k、峰值顶格），与 pins
无关；sampled-LRU 也没有浪费 slot（overflow 时 slots 8191/8192 全 pin）。

## 256k 8 组 + retry：贴容量边，overflow 不保证归零

prompt_n=261985（target 262144，-c 270336），两跑无 stats：
overflow 0/0，hash dcc9a433 / 014ae98c 异，acceptance 0.8944/0.8887，
prefill 2932/2945 tok/s，decode 200/202 tok/s，ms/轮 13.94/13.78。
带 stats 一跑：overflow 4563（2 次 resolve，单次 max 2702），hash
fc01c0c6。staged max 57325 顶格、ovf_used max 51854。对比 8 组 128k
staged max 52565（余量 4779）、overflow 0，hash 多数跑 b50dc529（带
stats 复现），争用下一跑曾 959ad18f。distinct 随上下文涨：128k 余量
4.8k，256k 已越界——8 组 + ovf 49152 不是任意上下文的保证，overflow
归零与否在 256k 是竞态/轨迹相关的。hash 异在 overflow 0 时也发生
（256k 两跑、128k 争用一跑），overflow 不是唯一非确定源，此点未修、
不在本轮范围，如实记录。

## 修法：ovf 默认按 distinct 上界 sizing（16×cache_rows）

`src/llama-kv-cache.cpp`：`tiered_ovf_rows` 默认 6*cache_rows →
16*cache_rows（49152→131072），容量 8192+131072=139264 > 8 组 distinct
上界 131328，默认 chunk 容量 overflow 在任意上下文不可能（attempts
竞态由 retry pass 处理）。代价是 temp staging 对 +81920 行 VRAM（共享
一对、逐 chunk 只拷 slots 8193 行、fill/FA 流量不变，prefill 预期无
变化，验证段实测）。env LLAMA_KV_TIERED_OVF_ROWS 仍可调小，构造警告
在容量低于上界时照常触发。chunk 16 组（env）上界 262656 仍可溢出，
非默认、警告口径按默认 chunk 计。注释同步修正「overflow rows per
entry」旧说法（行按 distinct、计数按 entry）。

## 先 commit 后验

fork qwen4-special 9f297649 → **edac099a**（ovf 16× + 注释 + 本报告/
脚本，Git Data API）。上机验证 committed 代码（patch 栈 + default8 +
retry + edit_ovf，kv md5 a0a38420 与 fork 一致，无 chunk/ovf env 即新
默认；RoboRun eval_q100 争用，速度相对比较）：
- 32k 两跑：overflow 0/0，hash 全同 462ee0d7（与改前默认同），
  acceptance 0.9001/0.9001，prefill 4175/3735 tok/s（争用，独占时
  4884），decode 250/240。
- 128k 单跑：overflow 0，hash 959ad18f（争用变体，独占/stats 跑为
  b50dc529），acceptance 0.9228，prefill 3077，decode 231。
- 256k 两跑：overflow 0/0，hash f898419f / efe12554 异（非确定源未
  修，见上），acceptance 0.7719/0.8787，prefill 2629/2613，decode
  178/193。带 stats 一跑 overflow 0，staged max 57019、pinned_ovf
  max 48845（新容量 139264，余量 2.4×），构造警告不再触发。
- prefill 代价变化未隔离：争用使各档绝对速度低于独占基线（32k
  -15~-24%），机制上 temp 对只多分配 81920 行、逐 chunk 拷贝/fill/FA
  流量不变，预期无代价；要干净数字需 GPU 独占复测。server 显存
  256k ctx 约 24979 MiB（含 eval 基线 1854 MiB）。
收尾 production health ok、18081 无残留、WSL repo clean @630d9923e
（revert+rebuild）。未动 RoboRun/Ariad/upstream，production 未部署
（master build、无 tiered env）。
