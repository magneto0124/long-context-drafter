"""Paired MRCR report. Never compare unpaired partial results."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from common import MODES, aggregate, read, write, grade


def compare(root, modes):
    full, short = read(root/"inputs.json"), read(root/"short.json")
    for a,b in zip(full,short,strict=True):
        assert all(a[k]==b[k] for k in ("id","row","shard","answer","random_string_to_prepend"))
        assert len(b["ids"])<=2047 and len(b["needles"])==2 and set(b["needles"])<=set(b["kept"])
    records = {}
    for m in modes:
        folder = root/m
        rows = short if m=="short" else full
        config = read(folder/"config.json")
        assert config["input_hash"]==hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        assert config["mode"]==m
        records[m] = {}
        for path in folder.glob("item-*.json"):
            r = read(path)
            i = r["id"]
            assert rows[i]["id"]==i and len(rows[i]["ids"])==r["input_len"]
            assert grade(r["text"],rows[i])==r["score"]
            if m in ("anchor","allpages","p90"):
                s = r["selection"]
                assert s["calls"]==len(r["rounds"])
                assert s["lags"]==[a for _,a in r["rounds"][:-1]]
                if m=="p90":
                    assert all(512<=n<=2047 and (n==2047 or f>=.9) and local==512
                               for n,f,local in zip(s["reads"],s["coverage"],s["last512"],strict=True))
                elif s["calls"]:
                    assert s["history_read"]==2047
            records[m][i] = r
    ids = sorted(set.intersection(*(set(rows) for rows in records.values())))
    if not ids:
        raise ValueError("No shared completed samples")
    summary = {m: aggregate([records[m][i] for i in ids]) for m in modes}
    for a,b in [("baseline","hidraft"),("baseline","anchor"),("hidraft","anchor"),
                ("baseline","short"),("short","anchor"),("anchor","allpages"),("anchor","p90")]:
        if a not in modes or b not in modes:
            continue
        def counts(m):
            return [(sum(x for _,x in records[m][i]["rounds"]),len(records[m][i]["rounds"])) for i in ids]
        left,right = counts(a),counts(b)
        def ratio(pairs, idx):
            return sum(pairs[i][0] for i in idx)/sum(pairs[i][1] for i in idx)
        rng = random.Random(42)
        deltas = []
        for _ in range(10000):
            idx = rng.choices(range(len(ids)),k=len(ids))
            deltas.append(ratio(right,idx)-ratio(left,idx))
        deltas.sort()
        summary[b+"_vs_"+a] = dict(delta=summary[b]["acceptance_length"]-summary[a]["acceptance_length"],
            ci95=[deltas[250],deltas[9749]],
            different=[i for i in ids if records[a][i]["tokens"]!=records[b][i]["tokens"]])
    name = "six" if tuple(modes)==MODES else "_".join(modes)
    if len(ids)!=len(full):
        name += "_partial"
    write(root/(name+".json"),summary)
    with (root/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["id","long_tokens","short_tokens"]+[m+"_"+k for m in modes for k in ("length","score","tokens","rounds")])
        for i in ids:
            line = [i,len(full[i]["ids"]),len(short[i]["ids"])]
            for m in modes:
                r = records[m][i]
                line.extend([aggregate([r])["acceptance_length"],r["score"],len(r["tokens"]),len(r["rounds"])])
            w.writerow(line)
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes",nargs="*")
    args = parser.parse_args()
    if not set(args.modes)<=set(MODES):
        parser.error("unknown mode")
    print(json.dumps(compare(Path("mrcr50"), args.modes or MODES),indent=2))
