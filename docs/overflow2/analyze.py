#!/usr/bin/env python3
import re, sys, statistics
for fn in sys.argv[1:]:
    rows=[]
    for line in open(fn, errors="ignore"):
        m=re.search(r"resolve_stats clock=(\S+) epoch=(\d+) n=(\d+) cache_rows=(\d+) ovf_rows=(\d+) ovf_used=(\d+) pinned_slots=(\d+) pinned_ovf=(\d+) hits_delta=(\d+) misses_delta=(\d+) overflow_delta=(\d+)", line)
        if m:
            v=m.groups(); rows.append(dict(clock=v[0],epoch=int(v[1]),n=int(v[2]),cache=int(v[3]),ovf=int(v[4]),ovf_used=int(v[5]),ps=int(v[6]),po=int(v[7]),hits=int(v[8]),miss=int(v[9]),ov=int(v[10])))
    print(fn, "resolves", len(rows))
    if not rows: continue
    for n in sorted(set(r["n"] for r in rows)):
        g=[r for r in rows if r["n"]==n]
        staged=[r["ps"]+r["po"] for r in g]
        print(f" n={n} count={len(g)} staged_max={max(staged)} staged_mean={statistics.mean(staged):.0f} pinned_slots_max={max(r['ps'] for r in g)} pinned_slots_mean={statistics.mean([r['ps'] for r in g]):.0f} pinned_ovf_max={max(r['po'] for r in g)} ovf_used_max={max(r['ovf_used'] for r in g)} overflow_sum={sum(r['ov'] for r in g)} overflow_max_per_resolve={max(r['ov'] for r in g)} resolves_with_overflow={sum(1 for r in g if r['ov']>0)} live_entries_sum={sum(r['hits']+r['miss'] for r in g)} hits_sum={sum(r['hits'] for r in g)} misses_sum={sum(r['miss'] for r in g)}")
        # late-context slice: last quarter of resolves in log order
        late=g[len(g)*3//4:]
        print(f"  late_quarter staged_max={max(r['ps']+r['po'] for r in late)} staged_mean={statistics.mean([r['ps']+r['po'] for r in late]):.0f} overflow_sum={sum(r['ov'] for r in late)}")
    # epoch/pin reset evidence: one clock sequence
    clocks={}
    for r in rows: clocks.setdefault(r["clock"],[]).append(r)
    clock=max(clocks, key=lambda c: sum(r["ov"] for r in clocks[c]))
    seq=clocks[clock]
    print(f" clock {clock} resolves={len(seq)} epoch {seq[0]['epoch']}->{seq[-1]['epoch']}")
    step=max(1,len(seq)//12)
    for r in seq[::step][:13]:
        print(f"  epoch={r['epoch']} n={r['n']} pinned_slots={r['ps']} pinned_ovf={r['po']} staged={r['ps']+r['po']} ovf_used={r['ovf_used']} overflow_delta={r['ov']}")
