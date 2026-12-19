#!/usr/bin/env python3
import re, sys, itertools, os
H=os.path.expanduser("~/hidden-mtp/divergence")
def parse(label):
    ev=[]
    for line in open(f"{H}/server_div_{label}.log",errors="ignore"):
        if line.startswith("head draft"):
            m=re.search(r"pos=(\d+) row=(\d+) tok=(\d+) dtop1=(-?\d+) dl1=(\S+) dl2=(\S+) dmargin=(\S+)",line)
            if m: ev.append(("draft",int(m.group(1)),int(m.group(2)),int(m.group(3)),int(m.group(4)),float(m.group(5)),float(m.group(6)),float(m.group(7))))
        elif line.startswith("vtrace"):
            m=re.search(r"round=(\d+) i=(\d+) draft=(-?\d+) sampled=(\d+) top1=(\d+) l1=(\S+) l2=(\S+) margin=(\S+) ldraft=(\S+)",line)
            if m: ev.append(("vtrace",int(m.group(1)),int(m.group(2)),int(m.group(3)),int(m.group(4)),int(m.group(5)),float(m.group(6)),float(m.group(7)),float(m.group(8)),float(m.group(9))))
    return ev
runs={l:parse(l) for l in (sys.argv[1:] or ["run1","run2","run3","run4"])}
for l,ev in runs.items(): print(l,len(ev),"draft",sum(e[0]=="draft" for e in ev),"vtrace",sum(e[0]=="vtrace" for e in ev))
def key(e):
    return e[:5] if e[0]=="draft" else e[:6]
for a,b in itertools.combinations(runs,2):
    ea,eb=runs[a],runs[b]
    idx=None
    for i,(x,y) in enumerate(zip(ea,eb)):
        if key(x)!=key(y): idx=i; break
    print(f"\n== {a} vs {b} first key divergence idx={idx}")
    if idx is None: continue
    # float exactness before divergence
    ndiff=0; maxd=0.0; nfloat=0
    for x,y in zip(ea[:idx],eb[:idx]):
        fx=x[5:] if x[0]=="draft" else x[6:]
        fy=y[5:] if y[0]=="draft" else y[6:]
        for u,v in zip(fx,fy):
            nfloat+=1
            if u!=v: ndiff+=1; maxd=max(maxd,abs(u-v))
    print(f"pre-divergence floats {nfloat} differing {ndiff} maxabsdiff {maxd:.9g}")
    for j in range(max(0,idx-6),min(len(ea),idx+4)):
        print(a,j,ea[j])
        print(b,j,eb[j] if j<len(eb) else None)
# margin distribution near zero (all runs, eng segment pos>30000 / round>200 approx)
for l,ev in runs.items():
    dm=sorted(e[7] for e in ev if e[0]=="draft")
    vm=sorted(e[8] for e in ev if e[0]=="vtrace")
    print(l,"draft margin min",dm[:5],"vtrace margin min",vm[:5])
    print(l,"draft margin<0.01",sum(x<0.01 for x in dm),"<0.001",sum(x<0.001 for x in dm),
          "vtrace margin<0.01",sum(x<0.01 for x in vm),"<0.001",sum(x<0.001 for x in vm))
