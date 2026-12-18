#!/usr/bin/env python3
# usage: analyze2.py <sqlite> <label>
# All mtp_draft/mtp_process NVTX windows after short128 warmup (first 54 draft),
# memcpy bytes/kind, runtime sync, kernel counts; proc hfetch vs fetch durations.
import sqlite3, sys, collections, bisect
db = sqlite3.connect(sys.argv[1]); label = sys.argv[2]
strings = {r[0]: r[1] for r in db.execute("select id, value from StringIds")}
ranges = collections.defaultdict(list)
for s, e, t in db.execute("select start,end,text from NVTX_EVENTS where end is not null and text like 'mtp_%' order by start"):
    ranges[t].append((s, e))
for k, v in sorted(ranges.items()):
    d = sorted((e-s)/1000 for s, e in v)
    print(f"{label} RANGE {k} n={len(v)} med_us={d[len(d)//2]:.1f} mean_us={sum(d)/len(d):.1f}")
draft = ranges.get("mtp_draft", [])[54:]
proc = ranges.get("mtp_process", [])
# process windows overlapping steady draft span
if draft:
    proc = [w for w in proc if draft[0][0]-20_000_000 <= w[0] <= draft[-1][1]]
print(f"{label} steady draft windows={len(draft)} process windows={len(proc)}")
def load(q):
    try: return list(db.execute(q))
    except Exception as e: print("ERR", q, e); return []
kernels = load("select start,end,shortName,gridX from CUPTI_ACTIVITY_KIND_KERNEL")
memcpys = load("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")
runtime = load("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME")
print(f"{label} COUNTS kernels={len(kernels)} memcpy={len(memcpys)} runtime={len(runtime)}")
def in_wins(rows, wins):
    starts = [w[0] for w in wins]; out = []
    for r in rows:
        i = bisect.bisect_right(starts, r[0]) - 1
        if i >= 0 and wins[i][0] <= r[0] <= wins[i][1]:
            out.append(r)
    return out
def summ(tag, wins):
    if not wins: return
    n = len(wins)
    ks = in_wins(kernels, wins); ms = in_wins(memcpys, wins); rt = in_wins(runtime, wins)
    print(f"{label} {tag} win={n} win_us={sum(e-s for s,e in wins)/n/1000:.1f} kernels/win={len(ks)/n:.1f} kernel_us/win={sum(e-s for s,e,*_ in ks)/n/1000:.1f}")
    magg = collections.defaultdict(lambda: [0, 0.0, 0])
    for s, e, by, kind in ms:
        a = magg[(kind, by)]; a[0] += 1; a[1] += (e-s)/1000; a[2] += by
    print(f"{label} {tag} memcpy/win={len(ms)/n:.2f} memcpy_us/win={sum(v[1] for v in magg.values())/n:.1f} bytes/win={sum(v[2] for v in magg.values())/n:.0f}")
    for (kind, by), (c, us, tot) in sorted(magg.items(), key=lambda x: -x[1][2])[:12]:
        print(f"{label} {tag} M kind={kind} bytes={by} {c/n:.3f}/win {us/n:.2f}us/win")
    ragg = collections.defaultdict(lambda: [0, 0.0])
    for s, e, nid in rt:
        a = ragg[strings.get(nid, str(nid))]; a[0] += 1; a[1] += (e-s)/1000
    for nm, (c, us) in sorted(ragg.items(), key=lambda x: -x[1][1])[:10]:
        print(f"{label} {tag} R {us/n:8.1f}us/win {c/n:6.2f}/win {nm}")
summ("draft", draft)
summ("process", proc)
for sub in ("mtp_s0_proc","mtp_s0_sync","mtp_s1_proc","mtp_s1_sync","mtp_proc_decode","mtp_proc_fetch","mtp_proc_hfetch"):
    w = ranges.get(sub, [])
    if draft: w = [x for x in w if draft[0][0]-20_000_000 <= x[0] <= draft[-1][1]]
    summ(sub, w)
