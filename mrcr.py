"""Shared TP2 runner. Each successful request is an atomic checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from common import MODES, aggregate, grade, read, write


def gsm_rows(path, tok):
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        prompt = json.loads(line)["question"] + r"""
Please reason step by step, and put your final answer within \boxed{}."""
        text = tok.apply_chat_template([dict(role="user",content=prompt)], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        rows.append(dict(id=len(rows), ids=tok.encode(text,add_special_tokens=False)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES+("gsm8k",))
    parser.add_argument("--target", default="/home/models/Qwen3.8-27B")
    parser.add_argument("--draft", default="/home/models/Qwen3.8-27B-DFlash2")
    parser.add_argument("--gsm", type=Path, default=Path("../vllm-tools/datasets/gsm8k.jsonl"))
    parser.add_argument("--count", type=int, help="Only process this prefix, preserving resume compatibility")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from tp2 import load_tp, df, clock
    from hidraft import install

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        tok = AutoTokenizer.from_pretrained(args.target,local_files_only=True)
        eos = read(Path(args.target)/"generation_config.json")["eos_token_id"]
        eos = eos if isinstance(eos,list) else [eos]
        mode = args.mode
        root = Path("mrcr50")
        if mode=="gsm8k":
            data, dest = gsm_rows(args.gsm,tok), Path("gsm8k_tp2")
        else:
            data = read(root/("short.json" if mode=="short" else "inputs.json"))
            dest = root/mode
        assert data and (args.count is None or args.count>0)
        target,draft = load_tp(args.target,args.draft,device)
        selector = None if mode in ("baseline","short","gsm8k") else install(target,draft,mode)
        config = dict(mode=mode,target=args.target,draft=args.draft,tp=2,limit=2048,
                      input_hash=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),
                      selection=selector.config if selector else None, version="local-v1")
        path = dest/"config.json"
        if path.exists() and read(path)!=config:
            raise ValueError(f"Different run in {dest}")
        if not path.exists() and any(dest.glob("item-*.json")):
            raise ValueError("Checkpoints without configuration")
        if not rank:
            write(path,config)
        dist.barrier()
        records = [read(p) for p in sorted(dest.glob("item-*.json"))]
        done = {r["id"] for r in records}
        dist.barrier()
        for row in data[:args.count]:
            i = row["id"]
            if i in done:
                continue
            if selector:
                selector.reset()
            x = torch.tensor([row["ids"]],device=device)
            n = x.size(1)
            start = clock()
            with torch.inference_mode():
                result = df.dflash_generate(draft,target,x,2048,eos,return_stats=True)
            seconds = clock()-start
            if rank:
                continue
            tokens = result.output_ids[0,n:].tolist()
            text = tok.decode(tokens,skip_special_tokens=True)
            rounds = target.rounds()
            assert len(rounds)==len(result.acceptance_lengths)
            item = dict(id=i,input_len=n,tokens=tokens,text=text,rounds=rounds,
                        seconds=seconds,prefill=result.time_to_first_token,capped=tokens[-1] not in eos)
            if mode!="gsm8k":
                item["score"] = grade(text,row)
            if selector:
                item["selection"] = selector.stats()
                assert selector.calls==len(rounds)
                if mode!="hidraft":
                    assert selector.lags==[a for p,a in rounds[:-1]]
            write(dest/f"item-{i:03d}.json",item)
            records.append(item)
            metrics = aggregate(records)
            write(dest/"metrics.json",metrics)
            print(mode,i,metrics["acceptance_length"],flush=True)
        dist.barrier()
        if not rank:
            write(dest/"metrics.json",aggregate(records))
            print("COMPLETE",len(records),"/",len(data))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
