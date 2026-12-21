"""Ascend TP2 reference. Only move the local weight shards onto the NPU."""
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from transformers import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

from upstream.dflash import model as df


def reduce_output(module, args, output):
    dist.all_reduce(output)
    return output


def shard(proj, axis):
    if proj.bias is not None:
        raise ValueError("TP projections must be bias-free")
    if proj.weight.size(axis) % 2:
        raise ValueError("TP2 needs an even projection dimension")
    local = proj.weight.detach().chunk(2, dim=axis)[dist.get_rank()]
    proj.weight = torch.nn.Parameter(local.clone().contiguous(), requires_grad=False)
    proj.out_features, proj.in_features = proj.weight.shape
    if axis == 1:
        proj.register_forward_hook(reduce_output)


def parallelize(layers):
    for layer in layers:
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                assert proj.out_features % (2 * attn.head_dim) == 0
                shard(proj, 0)
            shard(attn.o_proj, 1)
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            shard(proj, 0)
        shard(layer.mlp.down_proj, 1)


def make_cache(config, block):
    # Drafter must keep the complete history, even for native sliding attention.
    if isinstance(config, df.Qwen3Config):
        return DynamicCache()
    cache = DynamicCache(config=config)
    cache.activate_past_recording(recurrent_states_to_keep=block)
    return cache


def clock():
    torch.npu.synchronize()
    return time.perf_counter()


class TargetAdapter(torch.nn.Module):
    def __init__(self, model, feature_ids):
        super().__init__()
        self.model = model
        self.config = model.config
        self.device = model.device
        self.features = [i+1 for i in feature_ids]
        self.matches = []

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.model.get_output_embeddings()

    def forward(self, tokens, cache, position_ids, **kw):
        self.cache = cache
        prefill = cache.get_seq_length() == 0
        if prefill:
            self.matches.clear()
        parts = {i: [] for i in self.features}
        for start in range(0, tokens.size(1), 2048):
            sl = slice(start, start+2048)
            out = self.model(tokens[:,sl], cache=cache, position_ids=position_ids[:,sl], **kw)
            logits = out.logits
            for i in parts:
                parts[i].append(out.hidden_states[i])
            del out
            if prefill:
                cache.crop(0)
        if not prefill:
            match = tokens[:,1:] == logits[:,:-1].argmax(-1)
            self.matches.append((match.size(1), match.long().cumprod(1).sum()))
        return SimpleNamespace(logits=logits, hidden_states={i: torch.cat(p,1) for i,p in parts.items()})

    def rounds(self):
        if not self.matches:
            return []
        counts = torch.stack([n for _,n in self.matches]).tolist()
        return [[p,a] for (p,_),a in zip(self.matches,counts)]


def load_tp(target_path, draft_path, device):
    assert dist.get_world_size()==2
    opts = dict(dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa")
    model, info = hf.Qwen3_5ForCausalLM.from_pretrained(target_path, output_loading_info=True, **opts)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError(str(info)[:1200])
    parallelize(model.model.layers)
    model.eval().to(device)
    draft = df.DFlash2DraftModel.from_pretrained(draft_path, **opts)
    assert draft.block_size == 8
    parallelize(draft.layers)
    draft.eval().to(device)
    df._make_cache = make_cache
    df._cuda_time = clock
    # A verification block may be entirely recurrent, leaving an empty chunk.
    original = hf.torch_chunk_gated_delta_rule

    def chunk(query, key, value, *args, **kwargs):
        if query.size(1)==0:
            return value, kwargs.get("initial_state")
        return original(query, key, value, *args, **kwargs)

    hf.torch_chunk_gated_delta_rule = chunk
    return TargetAdapter(model, draft.target_layer_ids), draft
