import json
from difflib import SequenceMatcher
from pathlib import Path

MODES = ("baseline", "hidraft", "anchor", "short", "allpages", "p90")


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def grade(text, row):
    prefix = row["random_string_to_prepend"]
    if not text.startswith(prefix):
        return 0.
    return SequenceMatcher(None, text.removeprefix(prefix), row["answer"].removeprefix(prefix)).ratio()


def aggregate(rows):
    pairs = [p for r in rows for p in r["rounds"]]
    assert pairs and all(0 <= a <= p <= 7 for p,a in pairs)
    n = len(pairs)
    proposed = sum(p for p,a in pairs)
    accepted = sum(a for p,a in pairs)
    result = dict(completed=len(rows), num_drafts=n, num_draft_tokens=proposed,
                  num_accepted_tokens=accepted, acceptance_length=1+accepted/n,
                  acceptance_rate=accepted/proposed if proposed else 0,
                  by_pos=[sum(a>=j for _,a in pairs)/n for j in range(1,8)])
    if "score" in rows[0]:
        result["score"] = sum(r["score"] for r in rows)/len(rows)
    if "reads" in rows[0].get("selection", {}):
        reads, cov, local = ([x for r in rows for x in r["selection"][k]]
                             for k in ("reads","coverage","last512"))
        assert len(reads)==len(cov)==len(local)==n
        result.update(mean_read=sum(reads)/n, mean_coverage=sum(cov)/n,
                      reached=sum(x>=.9 for x in cov), full=sum(x==2047 for x in reads),
                      mean_local=sum(local)/n)
    return result
