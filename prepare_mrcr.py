import argparse
import json
from pathlib import Path

from common import write, read


def shorten(messages, key, encode):
    targets = [i for i,m in enumerate(messages[:-1]) if m == messages[key]]
    assert len(targets)==2 and messages[key]["role"]=="user"
    assert all(messages[i+1]["role"]=="assistant" for i in targets)
    keep = set(targets)

    def pack():
        return encode([messages[j] for i in sorted(keep) for j in (i,i+1)] + [messages[-1]])

    ids = pack()
    if len(ids)>2047:
        raise ValueError("Both complete needles must fit within 2047 tokens")
    for i in reversed(range(len(messages)-2)):
        if i in keep or messages[i]["role"]!="user" or messages[i+1]["role"]!="assistant":
            continue
        keep.add(i)
        candidate = pack()
        if len(candidate)>2047:
            keep.remove(i)
        else:
            ids = candidate
        if len(ids)>=1984:
            break
    return ids, targets, sorted(keep)


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../vllm-tools/datasets/mrcr/2needle"))
    parser.add_argument("--target", default="/home/models/Qwen3.8-27B")
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.target, local_files_only=True)

    def encode(messages):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        return tok.encode(prompt, add_special_tokens=False)

    full, short = [], []
    for path in sorted(args.data.glob("*.parquet")):
        index = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                index += 1
                messages = json.loads(row["prompt"])
                ids = encode(messages)
                if len(ids)>30720:
                    continue
                item = dict(id=len(full), shard=path.name, row=index, ids=ids, answer=row["answer"],
                            random_string_to_prepend=row["random_string_to_prepend"])
                compact, needles, kept = shorten(messages, row["desired_msg_index"], encode)
                full.append(item)
                short.append(dict(item, ids=compact, needles=needles, kept=kept))
                if len(full)==args.count:
                    for name, rows in [("inputs",full),("short",short)]:
                        dest = Path("mrcr50") / (name+".json")
                        if dest.exists() and read(dest)!=rows:
                            raise ValueError(f"Refusing to overwrite {dest}")
                        write(dest, rows)
                    return
    raise ValueError(f"Only {len(full)} usable rows under {args.data}")


if __name__=="__main__":
    prepare()
