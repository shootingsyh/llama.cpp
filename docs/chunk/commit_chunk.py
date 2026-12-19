#!/usr/bin/env python3
import base64, importlib.util, sys
spec=importlib.util.spec_from_file_location("gh_client","/home/hatch/workspace/custom-connectors/custom.github/bin/client.py")
gh=importlib.util.module_from_spec(spec); spec.loader.exec_module(gh)
REPO="/repos/shootingsyh/llama.cpp"
EXPECTED=sys.argv[1]
HERE="/home/hatch/workspace/hidden-mtp/chunk"
FILES=[("src/models/qwen4exp.cpp","/tmp/forkedit/src/models/qwen4exp.cpp"),
("src/llama-kv-cache.cpp","/tmp/forkedit/src/llama-kv-cache.cpp"),
("ggml/src/ggml-cuda/internal-ops.cu","/tmp/forkedit/ggml/src/ggml-cuda/internal-ops.cu"),
("docs/chunk-size-report-20261218.md","/home/hatch/workspace/hidden-mtp/chunk-size-report-20261218.md"),
("docs/chunk/bench_chunk.py",f"{HERE}/bench_chunk.py"),
("docs/chunk/bench_chunk128.py",f"{HERE}/bench_chunk128.py"),
("docs/chunk/run_chunk.sh",f"{HERE}/run_chunk.sh"),
("docs/chunk/run_chunk2.sh",f"{HERE}/run_chunk2.sh"),
("docs/chunk/run_chunk3.sh",f"{HERE}/run_chunk3.sh"),
("docs/chunk/run_chunk4.sh",f"{HERE}/run_chunk4.sh"),
("docs/chunk/edit_reasons.py",f"{HERE}/edit_reasons.py"),
("docs/chunk/edit_sizing.py",f"{HERE}/edit_sizing.py"),
("docs/chunk/edit_tempforce.py",f"{HERE}/edit_tempforce.py"),
("docs/chunk/edit_retry.py",f"{HERE}/edit_retry.py"),
("docs/chunk/edit_default8.py",f"{HERE}/edit_default8.py"),
("docs/chunk/edit_retry_final.py",f"{HERE}/edit_retry_final.py")]
MSG=("tiered: default prefill chunk 8 groups + resolve retry pass for attempts-exhausted entries\n\n"
"32k overflow was resolve attempts exhaustion racing duplicate claims (oi_past=0), "
"not staging capacity: chunk 4/8 alone and OVF_ROWS=24624 all still overflowed and "
"diverged. A same-epoch retry pass over marked entries zeroes it; chunk 8 (vs 16) "
"also fits the staging distinct count at 128k and is bit-identical across runs, "
"at ~10.5% prefill cost. See docs/chunk-size-report-20261218.md.")
branch=gh.call("GET",REPO+"/branches/qwen4-special"); head=branch["commit"]["sha"]; tree=branch["commit"]["commit"]["tree"]["sha"]
print("head",head)
if head!=EXPECTED: print("ABORT head moved",file=sys.stderr); sys.exit(1)
entries=[]
for path,local in FILES:
    data=open(local,"rb").read()
    blob=gh.call("POST",REPO+"/git/blobs",{"content":base64.b64encode(data).decode(),"encoding":"base64"})
    print("blob",path,blob["sha"],len(data))
    entries.append({"path":path,"mode":"100644","type":"blob","sha":blob["sha"]})
new_tree=gh.call("POST",REPO+"/git/trees",{"base_tree":tree,"tree":entries})
commit=gh.call("POST",REPO+"/git/commits",{"message":MSG,"tree":new_tree["sha"],"parents":[head]})
print("commit",commit["sha"])
gh.call("PATCH",REPO+"/git/refs/heads/qwen4-special",{"sha":commit["sha"],"force":False})
b2=gh.call("GET",REPO+"/branches/qwen4-special")
print("branch_head",b2["commit"]["sha"])
assert b2["commit"]["sha"]==commit["sha"]
print("COMMIT_OK",commit["sha"])
