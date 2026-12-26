"""Reconstruct the frozen IOI selection from three user-supplied, hash-checked files."""
from collections import defaultdict
from functools import lru_cache
from reproduce import argparse, data, hashlib, integrity, json, Path, table

def require(test, reason):
    if not test:
        raise ValueError(reason)


VIEWS = {
    "IO_S_S": ("s1_io_flip_counterfactual", "s1_ioi_flip_s2_ioi_flip_counterfactual"),
    "S_IO_S": ("original", "s2_io_flip_counterfactual"),
}



def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def view(row, order):
    left, right = VIEWS[order]
    a, b = row if left == "original" else row[left], row[right]
    meta = row["metadata"]
    io, s = meta["indirect_object"], meta["subject"]
    require(io != s and a["choices"] == b["choices"] == [io, s], "name mismatch")
    require(a["answerKey"] == 0 and b["answerKey"] == 1, "answer did not flip")
    names = (io, s) if order == "IO_S_S" else (s, io)
    for item, third in [(a, s), (b, io)]:
        expect = row["template"].format(name_A=names[0], name_B=names[1], name_C=third, **meta)
        require(expect == item["prompt"], "unexpected role order")
    return a["prompt"], b["prompt"], io, s


def eligible(tok, prompts, io, s, order):
    texts = [v for p in prompts for v in (p, p + " " + io, p + " " + s)]
    encoded = [x.ids for x in tok.encode_batch(texts, add_special_tokens=False)]
    a, b, c, d, e, f = encoded
    if len(a) != len(d) or len(a) >= 1024:
        return "length", None
    if any(v[:-1] != u for u, v in ((a,b), (a,c), (d,e), (d,f))):
        return "continuation", None
    i, j = b[-1], c[-1]
    if (i, j) != (e[-1], f[-1]) or i == j:
        return "ambiguous_tokens", None
    positions = [k for k, x in enumerate(a) if x in (i, j)]
    if [a[k] for k in positions] != ([i, j, j] if order == "IO_S_S" else [j, i, j]):
        return "role_pattern", None
    if [k for k in range(len(a)) if a[k] != d[k]] != [positions[-1]] or d[positions[-1]] != i:
        return "donor_alignment", None
    return "eligible", dict(clean_ids=a, donor_ids=d, name_ids=[i, j])



def allocate(raw, tok_g, tok_o, cfg):
    a = cfg["allocation"]
    orders = a["orders"]
    assert list(VIEWS) == orders and a["quota_per_cell"] == 1
    assert len(raw) == cfg["corpus"]["size"] == 10000
    prior = table(data/"history.tsv")
    assert len(prior) == cfg["corpus"]["history_n"] == 34
    prior_ids = {int(r["index"]) for r in prior}
    prior_texts, prior_pairs = set(), set()
    for r in prior:
        c, d, i, j = view(raw[int(r["index"])], r["order"])
        prior_texts.update((text_sha(c), text_sha(d)))
        prior_pairs.add(frozenset((i, j)))
    assert (len(prior_ids), len(prior_texts), len(prior_pairs)) == (34, 68, 34)
    tkey = lambda t: text_sha(str(a["templates_seed"]) + "|" + t)
    rkey = lambda n: text_sha(str(a["examples_seed"]) + "|" + str(n))
    groups = defaultdict(list)
    for idx, row in enumerate(raw):
        if idx not in prior_ids:
            groups[row["template"]].append(idx)
    templates = sorted(groups, key=lambda t: (tkey(t), t.encode()))
    assert len(templates) == a["templates"] == 10
    assert set(templates) == {raw[i]["template"] for i in prior_ids}
    slots = [(t, o) for t in templates for o in orders]
    for ids in groups.values():
        ids.sort(key=lambda n: (rkey(n), n))

    @lru_cache(None)
    def tokens(model, idx, order):
        c, d, i, j = view(raw[idx], order)
        tok = tok_g if model == "gpt2" else tok_o
        why, ids = eligible(tok, (c, d), i, j, order)
        return len(ids["clean_ids"]) if why == "eligible" else None

    def visit(n, used_ids, used_names, used_texts):
        if n == len(slots):
            return []
        t, order = slots[n]
        rank = 0
        for idx in groups[t]:
            c, d, i, j = view(raw[idx], order)
            sha_c, sha_d = text_sha(c), text_sha(d)
            texts, names = {sha_c, sha_d}, frozenset((i, j))
            if texts & prior_texts or names in prior_pairs:
                continue
            # Compute GPT-2 eligibility lazily. Rank precedes prefix and Olmicro checks.
            g = tokens("gpt2", idx, order)
            if g is None:
                continue
            rank += 1
            if idx in used_ids or used_names & names or used_texts & texts:
                continue
            o = tokens("olmicro", idx, order)
            if o is None:
                continue
            suffix = visit(n+1, used_ids | {idx}, used_names | names, used_texts | texts)
            if suffix is not None:
                row = dict(slot=n+1, template_slot=n//2+1, order=order, index=idx,
                           candidate_rank=rank, gpt2_len=g, olmicro_len=o,
                           clean_sha=sha_c, donor_sha=sha_d)
                return [{k: str(v) for k, v in row.items()}] + suffix
        return None

    return visit(0, set(), set(), set())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "gpt2", "olmicro"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    integrity()
    import tokenizers
    require(tokenizers.__version__ == "0.22.2", "Use tokenizers 0.22.2.")
    cfg = json.loads((data/"protocol.json").read_bytes())

    def checked(path, digest):
        buf = path.read_bytes()
        require(hashlib.sha256(buf).hexdigest() == digest, "Input hash mismatch")
        return buf

    def load(name):
        digest = cfg["architectures"][name]["tokenizer_sha256"]
        tok = tokenizers.Tokenizer.from_str(checked(getattr(args, name), digest).decode("utf8"))
        tok.no_padding()
        tok.no_truncation()
        return tok

    raw = json.loads(checked(args.train, cfg["corpus"]["sha256"]))
    assert allocate(raw, load("gpt2"), load("olmicro"), cfg) == table(data/"panel.tsv")
    print("Reconstructed all 20 slots with matching ranks, token counts and text hashes.")


if __name__ == "__main__":
    main()

