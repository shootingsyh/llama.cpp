#!/usr/bin/env python3
# Summarize nsys sqlite: kernels/memcpy/runtime-API inside mtp_* NVTX ranges.
import sqlite3, sys, json, collections
db = sqlite3.connect(sys.argv[1]); db.row_factory = sqlite3.Row
tables = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
print("TABLES", [t for t in tables if any(k in t for k in ("NVTX", "KERNEL", "MEMCPY", "RUNTIME", "SYNC", "String"))])
strings = {}
try:
    for r in db.execute("select id, value from StringIds"): strings[r[0]] = r[1]
except Exception as e: print("StringIds err", e)
def name_of(r, *cols):
    for c in cols:
        if c in r.keys() and r[c] is not None:
            v = r[c]
            return strings.get(v, str(v)) if isinstance(v, int) else str(v)
    return "?"
ranges = collections.defaultdict(list)
try:
    for r in db.execute("select start, end, text, globalTid from NVTX_EVENTS where end is not null and text like 'mtp_%' order by start"):
        ranges[r["text"]].append((r["start"], r["end"], r["globalTid"]))
except Exception as e: print("NVTX err", e)
for k, v in sorted(ranges.items()):
    durs = sorted((e-s)/1000.0 for s, e, _ in v)
    print(f"RANGE {k} n={len(v)} med_us={durs[len(durs)//2]:.1f} mean_us={sum(durs)/len(durs):.1f}")
if not ranges:
    sys.exit(0)
# steady draft windows: skip warmup/short (first 108), keep windows where CUPTI
# kernel activity was not dropped (kernel count in window > 50)
_all_draft = ranges.get("mtp_draft", [])[108:]
_kstarts = sorted(r[0] for r in db.execute("select start from CUPTI_ACTIVITY_KIND_KERNEL"))
import bisect
draft = []
for s, e, t in _all_draft:
    n = bisect.bisect_right(_kstarts, e) - bisect.bisect_left(_kstarts, s)
    if n > 50:
        draft.append((s, e, t))
print(f"DRAFT windows total={len(_all_draft)} kernel_complete={len(draft)}")
draft = draft[:200]
proc = [r for r in ranges.get("mtp_process", []) if draft and r[0] >= draft[0][0]-5_000_000 and r[0] <= draft[-1][1]][:len(draft)]
print(f"WINDOWS draft={len(draft)} process={len(proc)} span_s={(draft[-1][1]-draft[0][0])/1e9:.2f}" if draft else "no draft")
def load(table, cols):
    try: return list(db.execute(f"select {cols} from {table}"))
    except Exception as e: print(table, "err", e); return []
kernels = load("CUPTI_ACTIVITY_KIND_KERNEL", "start,end,demangledName,shortName,gridX,gridY,gridZ,blockX")
memcpys = load("CUPTI_ACTIVITY_KIND_MEMCPY", "start,end,bytes,copyKind")
runtime = load("CUPTI_ACTIVITY_KIND_RUNTIME", "start,end,nameId,globalTid")
syncs = load("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "start,end,syncType")
print(f"COUNTS kernels={len(kernels)} memcpy={len(memcpys)} runtime={len(runtime)} sync={len(syncs)}")
def in_windows(rows, wins):
    # rows sorted by start; wins sorted, non-overlapping-ish
    out = []
    wi = 0
    for r in sorted(rows, key=lambda x: x["start"]):
        while wi < len(wins) and r["start"] > wins[wi][1]: wi += 1
        if wi < len(wins) and wins[wi][0] <= r["start"] <= wins[wi][1]:
            out.append(r)
    return out
def summarize(label, wins):
    if not wins: return
    n = len(wins)
    ks = in_windows(kernels, wins); ms = in_windows(memcpys, wins)
    rt = in_windows(runtime, wins); sy = in_windows(syncs, wins)
    kagg = collections.defaultdict(lambda: [0, 0.0])
    for r in ks:
        nm = name_of(r, "shortName", "demangledName")
        kagg[nm][0] += 1; kagg[nm][1] += (r["end"]-r["start"])/1000.0
    print(f"== {label} windows={n} kernels/win={len(ks)/n:.1f} kernel_us/win={sum(v[1] for v in kagg.values())/n:.1f}")
    for nm, (c, us) in sorted(kagg.items(), key=lambda x: -x[1][1])[:25]:
        print(f"  K {us/n:8.2f} us/win  {c/n:6.2f}/win  avg {us/c:7.2f}us  {nm[:110]}")
    magg = collections.defaultdict(lambda: [0, 0.0, 0])
    for r in ms:
        k = (r["copyKind"], r["bytes"])
        magg[k][0] += 1; magg[k][1] += (r["end"]-r["start"])/1000.0; magg[k][2] += r["bytes"]
    print(f"  memcpy/win={len(ms)/n:.2f} memcpy_us/win={sum(v[1] for v in magg.values())/n:.2f} bytes/win={sum(v[2] for v in magg.values())/n:.0f}")
    for (kind, by), (c, us, tot) in sorted(magg.items(), key=lambda x: -x[1][1])[:15]:
        print(f"  M kind={kind} bytes={by} {c/n:.2f}/win {us/n:.2f} us/win avg {us/c:.2f}us")
    ragg = collections.defaultdict(lambda: [0, 0.0])
    for r in rt:
        nm = strings.get(r["nameId"], str(r["nameId"]))
        ragg[nm][0] += 1; ragg[nm][1] += (r["end"]-r["start"])/1000.0
    print(f"  runtime/win={len(rt)/n:.1f} runtime_us/win={sum(v[1] for v in ragg.values())/n:.1f} sync/win={len(sy)/n:.2f} sync_us/win={sum((r['end']-r['start'])/1000 for r in sy)/n:.1f}")
    for nm, (c, us) in sorted(ragg.items(), key=lambda x: -x[1][1])[:15]:
        print(f"  R {us/n:8.2f} us/win  {c/n:6.2f}/win  avg {us/c:7.2f}us  {nm}")
    # GPU busy union vs window
    busy = 0.0
    for s, e, _ in wins:
        iv = sorted((r["start"], r["end"]) for r in ks+ms if s <= r["start"] <= e)
        cur_s = cur_e = None
        for a, b in iv:
            if cur_s is None: cur_s, cur_e = a, b
            elif a <= cur_e: cur_e = max(cur_e, b)
            else: busy += cur_e-cur_s; cur_s, cur_e = a, b
        if cur_s is not None: busy += cur_e-cur_s
    print(f"  window_us/win={sum(e-s for s,e,_ in wins)/n/1000:.1f} gpu_busy_us/win={busy/n/1000:.1f}")
summarize("mtp_draft", draft)
summarize("mtp_process", proc)
for sub in ("mtp_s0_proc", "mtp_s0_sync", "mtp_s1_proc", "mtp_s1_sync", "mtp_proc_decode", "mtp_proc_fetch", "mtp_proc_hfetch"):
    w = [r for r in ranges.get(sub, []) if draft and draft[0][0]-5_000_000 <= r[0] <= draft[-1][1]]
    summarize(sub, w)
