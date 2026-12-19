#!/usr/bin/env python3
import base64, importlib.util, sys
spec=importlib.util.spec_from_file_location("gh_client","/home/hatch/workspace/custom-connectors/custom.github/bin/client.py")
gh=importlib.util.module_from_spec(spec); spec.loader.exec_module(gh)
REPO="/repos/shootingsyh/llama.cpp"; EXPECTED="9f297649df31364196886db68697d522ac9c21f0"
HERE="/home/hatch/workspace/hidden-mtp/overflow2"
FILES=[("src/llama-kv-cache.cpp","/tmp/forkedit2/src/llama-kv-cache.cpp"),
("docs/overflow-report-20261219.md","/home/hatch/workspace/hidden-mtp/overflow-report-20261219.md"),
("docs/overflow2/edit_ovf.py",f"{HERE}/edit_ovf.py"),
("docs/overflow2/edit_stats.py",f"{HERE}/edit_stats.py"),
("docs/overflow2/analyze.py",f"{HERE}/analyze.py"),
("docs/overflow2/bench256.py",f"{HERE}/bench256.py"),
("docs/overflow2/run_diag.sh",f"{HERE}/run_diag.sh"),
("docs/overflow2/run_diag2.sh",f"{HERE}/run_diag2.sh")]
MSG=("tiered: size temporary overflow rows past the chunk distinct bound (16x cache rows)\n\n"
"Pins do not accumulate across chunks: tiered_cache_epoch bumps the epoch and "
"resets the overflow cursor before every resolve, so age==epoch pins are stale "
"by the next chunk. The 128k 16-group overflow is real capacity: distinct bound "
"is 128 tokens x 2052 = 262656, not 32816, and measured staged distinct hits "
"the 57344 capacity with overflow entries counting per duplicate entry. At 256k "
"the 8-group distinct count also reaches capacity (staged max 57325, one run "
"4563 overflow entries), so 6x cache rows is not a guarantee. 16x puts capacity "
"139264 past the 8-group bound 131328 at any context length. See "
"docs/overflow-report-20261219.md.")
branch=gh.call("GET",REPO+"/branches/qwen4-special"); head=branch["commit"]["sha"]; tree=branch["commit"]["commit"]["tree"]["sha"]
print("head",head); assert head==EXPECTED, head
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
b2=gh.call("GET",REPO+"/branches/qwen4-special"); print("branch_head",b2["commit"]["sha"])
assert b2["commit"]["sha"]==commit["sha"]; print("COMMIT_OK",commit["sha"])
