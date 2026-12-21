"""HiDraft-style page retrieval for the TP2 DFlash2 reference runner.

One request at a time. Full pre-RoPE drafter KV remains on device; only
the attention working set is compressed. No host offload or async prefetch.
"""
from types import MethodType

import torch
import torch.distributed as dist
from torch.nn import functional as F

from policies import select
from tp2 import df, hf


def page_mass(q, k, scale, page):
    """Causal page mass over the last committed queries and all local TP heads."""
    b, heads, nq, dim = q.shape
    kv_heads, length = k.size(1), k.size(2)
    assert b == 1 and heads % kv_heads == 0 and nq <= length
    q = q.reshape(b, kv_heads, (heads // kv_heads) * nq, dim)
    logits = (q @ k.transpose(-1, -2)).reshape(heads, nq, length).float() * scale
    pos = torch.arange(length, device=k.device)
    logits.masked_fill_(pos[None, :] > pos[-nq:, None], -torch.inf)
    masses = logits.softmax(dim=-1).sum((0, 1))
    if page == 1:
        return masses
    return masses[:length//page*page].reshape(-1, page).sum(1)


def choose(scores, n, budget, recent, page):
    """Page-aligned retrieval. Fold the incomplete far page into the local tail."""
    if n <= budget:
        return torch.arange(n, device=scores.device)
    pages = (n - recent) // page
    boundary = pages * page
    far_budget = budget - (n - boundary)
    count = (far_budget + page - 1) // page
    best = scores[:pages].topk(count).indices
    # Use the suffix of the lowest-scoring selected page for a partial budget.
    offsets = torch.arange(page, device=scores.device)
    far = (best[:, None] * page + offsets).reshape(-1)
    if far_budget % page:
        far = torch.cat((far[:-page], far[-(far_budget % page):]))
    return torch.cat((far.sort().values, torch.arange(boundary, n, device=scores.device)))


class Selection:
    def __init__(self, target, draft, mode):
        self.mode = mode
        self.target = target
        self.rotary = draft.rotary_emb
        self.block = draft.block_size
        self.config = dict(layer=35, queries=8, page=64, budget=2047, recent=512)
        if mode == "allpages":
            self.config["recent"] = 0
        self.reset()

    def reset(self):
        self.pending = None
        self.lags, self.reads, self.coverage, self.last512 = [], [], [], []
        self.query = None
        self.tail = None
        self.end = 0
        self.calls = 0
        self.previous = None
        self.changed = None
        self.first = None

    def capture_query(self, module, args, output):
        self.query = output[:, -self.config["queries"]:].transpose(1, 2)

    def record(self, module, args, kwargs, output):
        # After the target layer has updated its KV cache. Replayed prefixes
        # overwrite the rejected suffix. Keep enough Q for the largest rollback.
        q = self.query
        cos, sin = kwargs["position_embeddings"]
        size = q.size(2)
        q, _ = hf.apply_rotary_pos_emb(q, q, cos[:, -size:], sin[:, -size:])
        self.query = None
        cache = kwargs["cache"]
        end = cache.layers[module.layer_idx].keys.size(2)
        start = end - size
        if self.tail is not None and start < self.end:
            overlap = self.end - start
            assert overlap <= self.tail.size(2)
            self.tail = self.tail[:, :, :self.tail.size(2)-overlap]
        if self.tail is not None and start <= self.end:
            q = torch.cat((self.tail, q), dim=2)
        self.tail = q[:, :, -(self.block+self.config["queries"]):].contiguous()
        self.end = end
        self.scale = module.scaling
        if self.calls and self.mode != "hidraft":
            cutoff = self.n + 1
            stop = self.tail.size(2) - (end - cutoff)
            q = self.tail[:, :, max(0, stop-self.config["queries"]):stop]
            self.pending = (cutoff, self.score(q, cache.layers[module.layer_idx].keys[:, :, :cutoff]))

    def score(self, q, k):
        unit = 1 if self.mode in ("allpages", "p90") else self.config["page"]
        scores = page_mass(q, k, self.scale, unit)
        dist.all_reduce(scores)
        return scores

    def indices(self, scores, n):
        c = self.config
        if self.mode not in ("allpages", "p90"):
            return choose(scores, n, c["budget"], c["recent"], c["page"])
        ids, fraction = select(scores.tolist(), n, c["page"], c["budget"], c["recent"],
                               .9 if self.mode == "p90" else None)
        self.reads.append(len(ids))
        self.coverage.append(fraction)
        self.last512.append(sum(i >= n-512 for i in ids))
        return torch.tensor(ids, dtype=torch.long, device=scores.device)

    def prepare(self, module, args, kw):
        config = self.config
        noise = kw["noise_embedding"]
        cache = kw["past_key_values"]
        n = cache.get_seq_length() + kw["target_hidden"].size(1)
        k = self.target.cache.layers[config["layer"]].keys
        assert k.size(2) == n and 0 <= self.end - n < self.block
        # Native rollback cropped the target K/V. Drop rejected Q as well.
        self.tail = self.tail[:, :, :self.tail.size(2)-(self.end-n)]
        self.end = n
        if self.pending is not None:
            cutoff, scores = self.pending
            self.pending = None
            self.lags.append(n-cutoff)
        else:
            assert not self.calls or self.mode == "hidraft"
            scores = self.score(self.tail[:, :, -config["queries"]:], k)
        ids = self.indices(scores, n)
        dist.broadcast(ids, src=0)
        self.ids = ids
        self.n = n
        self.calls += 1
        slots = torch.arange(ids.numel()+noise.size(1), device=ids.device)[None]
        self.rope = self.rotary(noise, slots)
        if self.first is None:
            self.first = ids
            self.changed = ids.new_zeros(())
        elif self.previous.shape == ids.shape:
            stop = max(0, ids.numel()-config["recent"])
            self.changed += (ids[:stop] != self.previous[:stop]).any().long()
        self.previous = ids

    def stats(self):
        if not self.calls:
            return dict(calls=0, lags=[])
        extra = dict(reads=self.reads, coverage=self.coverage, last512=self.last512) if self.reads else {}
        return dict(calls=self.calls, lags=self.lags, **extra, history_read=self.ids.numel(), backing_length=self.n,
                    far_changes=int(self.changed), first_ids=self.first[:8].tolist(),
                    last_ids=self.ids[-8:].tolist())


def sparse_attention(self, hidden_states, target_hidden, position_embeddings, attention_mask,
                     past_key_values=None, **kwargs):
    sel = self.selection
    b, length, _ = hidden_states.shape
    assert b == 1 and attention_mask is None and not self.is_causal
    q = self.q_norm(self.q_proj(hidden_states).view(b, length, -1, self.head_dim)).transpose(1, 2)
    def project(proj):
        return torch.cat((proj(target_hidden), proj(hidden_states)), 1).view(b, -1, self.k_proj.out_features // self.head_dim, self.head_dim)
    k = self.k_norm(project(self.k_proj)).transpose(1, 2)
    v = project(self.v_proj).transpose(1, 2)
    # Original DynamicCache.crop drops all speculative noise slots after draft.
    # Keep raw keys here, never store keys rotated at a transient slot.
    k, v = past_key_values.update(k, v, self.layer_idx)
    assert k.size(2) == sel.n + length
    def compact(x):
        return torch.cat((x.index_select(2, sel.ids), x[:, :, -length:]), dim=2)
    k, v = compact(k), compact(v)
    q, k = df.apply_rotary_pos_emb(q, k, *sel.rope)
    mask = df._attention_mask(q, k, is_causal=False, sliding_window=self.sliding_window)
    out, weights = df.ALL_ATTENTION_FUNCTIONS["sdpa"](
        self, q, k, v, mask, dropout=0., scaling=self.scaling,
        sliding_window=self.sliding_window, **kwargs)
    return self.o_proj(out.reshape(b, length, -1)), weights


def install(target, draft, mode="hidraft"):
    sel = Selection(target, draft, mode)
    layer = target.model.model.layers[sel.config["layer"]].self_attn
    layer.q_norm.register_forward_hook(sel.capture_query)
    layer.register_forward_hook(sel.record, with_kwargs=True)
    draft.register_forward_pre_hook(sel.prepare, with_kwargs=True)
    for layer in draft.layers:
        attn = layer.self_attn
        assert attn.sliding_window == sel.config["budget"] + 1
        attn.selection = sel
        attn.forward = MethodType(sparse_attention, attn)
    return sel
