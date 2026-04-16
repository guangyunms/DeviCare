import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from pyhealth.tokenizer import Tokenizer
# ----------------------------
#  Helper utils (与你原来的一致)
# ----------------------------
def aggregate_tensors(tensors, device):
    max_len = max([x.size(1) for x in tensors])
    padded_inputs = []
    lengths = []

    for x in tensors:
        lengths.append(x.size(0))
        padding = torch.zeros(x.size(0), max_len - x.size(1), x.size(2)).to(device)
        padded_x = torch.cat((x, padding), dim=1)
        padded_inputs.append(padded_x)

    aggregated_tensor = torch.cat(padded_inputs, dim=0)
    return aggregated_tensor, lengths

def split_tensor(tensor, lengths, max_len):
    index = 0
    outputs = []
    for length in lengths:
        output_tensor = tensor[index:index + length]
        outputs.append(output_tensor)
        index += length
    outputs = [x[:, :max_len, :] for x in outputs]
    return outputs

def extract_and_transpose(tensor_list):
    processed_tensors = []
    for tensor in tensor_list:
        last_seq = tensor[:, -1:, :]
        transposed_seq = last_seq.transpose(0, 1)
        processed_tensors.append(transposed_seq)
    return processed_tensors

# ----------------------------
#  因果模块：CausalGate, CausalEncoder, DeviationCorrectionLayer
# ----------------------------
class CausalGate(nn.Module):
    """
    gate = sigmoid( MLP([visit_repr, delta_stat]) )
    输出 gate scalar in (0,1) 表示 delta 对表示的影响强度
    """
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, visit_repr, delta_stat):
        """
        visit_repr: (B, D)
        delta_stat: (B, 1)  或 (B,)  (标量，反映该 visit 的 delta magnitude)
        returns: gate: (B, 1)
        """
        if delta_stat.dim() == 1:
            delta_stat = delta_stat.unsqueeze(-1)
        x = torch.cat([visit_repr, delta_stat], dim=-1)
        gate = self.net(x)  # (B,1)
        return gate

class CausalDeltaTransformer4DDynamic(nn.Module):
    """
    Transformer-based causal encoder with dynamic (per-batch) padding.
    Now uses concat + fuse for event features and supports optional inj_item embedding.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_delta_levels: int = 9,   # include padding index if you use padding_idx=0
        inj_item_tokenizer: Optional[Tokenizer] = None,  # if provided, create inj_item embedding
        device: str = "cpu",
        dropout: float = 0.1,
        nhead: int = 2,
        event_transformer_layers: int = 2,
        day_transformer_layers: int = 2,
        visit_transformer_layers: int = 2,
    ):
        super().__init__()
        self.device = device
        self.D = embedding_dim
        self.use_inj = inj_item_tokenizer is not None

        # continuous scalar projections
        self.proj_amount = nn.Linear(1, self.D)
        self.proj_rel = nn.Linear(1, self.D)
        self.delta_emb_layer = nn.Linear(1, self.D, bias=False)

        # categorical embeddings
        self.delta_level_emb = nn.Embedding(num_delta_levels, self.D, padding_idx=0)
        self.delta_sign_emb = nn.Embedding(3, self.D, padding_idx=0)  # map -1/0/1 -> 0/1/2 before passing

        # inj_item embedding (optional)
        # inj_item embedding
        if inj_item_tokenizer is not None:
            self.inj_item_emb = nn.Embedding(
                inj_item_tokenizer.get_vocabulary_size(),
                self.D,
                padding_idx=inj_item_tokenizer.get_padding_index()
            )
            self.inj_item_tokenizer = inj_item_tokenizer
        else:
            self.inj_item_emb = None

        # fuse MLP: concat all component embeddings then reduce to D
        comp_cnt = 5 + (1 if self.use_inj else 0)   # amt_proj, rel_proj, lvl_emb, sign_emb, (optional inj_emb)
        self.fuse = nn.Sequential(
            nn.Linear(comp_cnt * self.D, self.D),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # transformer stacks (all expect d_model == self.D)
        event_layer = nn.TransformerEncoderLayer(
            d_model=self.D, nhead=nhead, dropout=dropout, batch_first=True, dim_feedforward=self.D * 2
        )
        self.event_transformer = nn.TransformerEncoder(event_layer, num_layers=event_transformer_layers)

        day_layer = nn.TransformerEncoderLayer(
            d_model=self.D, nhead=nhead, dropout=dropout, batch_first=True, dim_feedforward=self.D * 2
        )
        self.day_transformer = nn.TransformerEncoder(day_layer, num_layers=day_transformer_layers)

        visit_layer = nn.TransformerEncoderLayer(
            d_model=self.D, nhead=nhead, dropout=dropout, batch_first=True, dim_feedforward=self.D * 2
        )
        self.visit_transformer = nn.TransformerEncoder(visit_layer, num_layers=visit_transformer_layers)

        # small heads
        self.event_attention = nn.Linear(self.D, 1)
        self.fc_out = nn.Sequential(nn.Linear(self.D, self.D), nn.GELU(), nn.Dropout(dropout))

    # ---------------- utilities ----------------
    @staticmethod
    def _pad_1d_list_of_lists(seqs: List[List[float]], pad_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        N = len(seqs)
        L = max((len(s) for s in seqs), default=0)
        if L == 0:
            return torch.zeros((N, 0, 1)), torch.ones((N, 0), dtype=torch.bool)
        out = torch.full((N, L, 1), fill_value=pad_value, dtype=torch.float)
        mask = torch.ones((N, L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            if len(s) == 0:
                continue
            arr = torch.tensor(s, dtype=torch.float).view(-1, 1)
            out[i, :arr.size(0), 0] = arr[:, 0]
            mask[i, :arr.size(0)] = False
        return out, mask

    @staticmethod
    def _pad_1d_list_of_int_lists(seqs: List[List[int]], pad_value: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        N = len(seqs)
        L = max((len(s) for s in seqs), default=0)
        if L == 0:
            return torch.zeros((N, 0), dtype=torch.long), torch.ones((N, 0), dtype=torch.bool)
        out = torch.full((N, L), fill_value=pad_value, dtype=torch.long)
        mask = torch.ones((N, L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            if len(s) == 0:
                continue
            arr = torch.tensor(s, dtype=torch.long)
            out[i, :arr.size(0)] = arr
            mask[i, :arr.size(0)] = False
        return out, mask

    # ---------------- main forward ----------------
    def forward(
        self,
        batch_amount_conts,
        batch_delta_rels,
        batch_delta_levels,
        batch_delta_signs,
        batch_inj_items: Optional[List] = None   # nested lists same shape as other inputs
    ):
        """
        Inputs are nested lists: batch -> visits -> days -> events (scalars or ints).
        batch_inj_items optional; when provided, elements should be integers or int-convertible IDs.
        """
        B = len(batch_amount_conts)

        # ---------------- event-level flattening ----------------
        event_seq_list = []
        event_rel_list = []
        event_lvl_list = []
        event_sign_list = []
        event_inj_list = []  # may contain None or empty lists if not provided
        map_bvd = []

        for b in range(B):
            visits = batch_amount_conts[b]
            rel_visits = batch_delta_rels[b]
            lvl_visits = batch_delta_levels[b]
            sign_visits = batch_delta_signs[b]
            inj_visits = None
            if batch_inj_items is not None:
                inj_visits = batch_inj_items[b]

            for v_idx in range(len(visits)):
                days = visits[v_idx]
                rel_days = rel_visits[v_idx] if v_idx < len(rel_visits) else [[] for _ in days]
                lvl_days = lvl_visits[v_idx] if v_idx < len(lvl_visits) else [[] for _ in days]
                sign_days = sign_visits[v_idx] if v_idx < len(sign_visits) else [[] for _ in days]
                inj_days = inj_visits[v_idx] if (inj_visits is not None and v_idx < len(inj_visits)) else None

                for d_idx in range(len(days)):
                    evts = list(days[d_idx]) if d_idx < len(days) else []
                    rels = list(rel_days[d_idx]) if d_idx < len(rel_days) else []
                    lvls = [int(x) for x in lvl_days[d_idx]] if d_idx < len(lvl_days) else []
                    signs = [int(x) + 1 for x in sign_days[d_idx]] if d_idx < len(sign_days) else []  # map -1/0/1 -> 0/1/2

                    inj_evts = self.inj_item_tokenizer.convert_tokens_to_indices(inj_days[d_idx]) if self.inj_item_emb else []

                    event_seq_list.append(evts)
                    event_rel_list.append(rels)
                    event_lvl_list.append(lvls)
                    event_sign_list.append(signs)
                    event_inj_list.append(inj_evts if inj_evts is not None else [])
                    map_bvd.append((b, v_idx, d_idx))

        N_event_units = len(event_seq_list)
        if N_event_units == 0:
            causal_emb_zero = torch.zeros((B, self.D), device=self.device)
            return causal_emb_zero, causal_emb_zero, {'mean_delta_rel': torch.zeros(B, device=self.device)}

        # ---------------- pad event-level ----------------
        evt_vals_tensor, evt_mask = self._pad_1d_list_of_lists(event_seq_list)
        rel_vals_tensor, rel_mask = self._pad_1d_list_of_lists(event_rel_list)
        lvl_tensor, lvl_mask = self._pad_1d_list_of_int_lists(event_lvl_list)
        sign_tensor, sign_mask = self._pad_1d_list_of_int_lists(event_sign_list)

        # inj items pad (int) if we have embedding available and data provided
        if self.use_inj:
            inj_tensor, inj_mask = self._pad_1d_list_of_int_lists(event_inj_list)
        else:
            inj_tensor, inj_mask = None, None

        # move to device
        evt_vals_tensor = evt_vals_tensor.to(self.device)    # (N, L, 1)
        rel_vals_tensor = rel_vals_tensor.to(self.device)
        lvl_tensor = lvl_tensor.to(self.device)
        sign_tensor = sign_tensor.to(self.device)
        evt_mask = evt_mask.to(self.device)

        if self.use_inj and inj_tensor is not None:
            inj_tensor = inj_tensor.to(self.device)
            inj_mask = inj_mask.to(self.device)

        # event continuous projections


        amt_proj = self.proj_amount(evt_vals_tensor)  # (N, L, D)
        rel_proj = self.proj_rel(rel_vals_tensor)     # (N, L, D)

        # discrete embeddings
        lvl_emb = self.delta_level_emb(lvl_tensor)    # (N, L, D)
        sign_emb = self.delta_sign_emb(sign_tensor)   # (N, L, D)

        # optional inj embedding
        if self.use_inj and inj_tensor is not None:
            inj_emb = self.inj_item_emb(inj_tensor)  # (N, L, D)
        else:
            inj_emb = None

        delta_indicator = (rel_vals_tensor.abs() > 1e-8).float()  # (N, L, 1)

        # 2. map to embedding dimension
        delta_emb_f = self.delta_emb_layer(delta_indicator)  # (N, L, D)

        # after computing amt_proj, rel_proj, lvl_emb, sign_emb (factual)
        # amt_mean_f = amt_proj.mean().item()
        # rel_mean_f = rel_proj.mean().item()
        # lvl_mean_f = lvl_emb.mean().item()
        # sign_mean_f = sign_emb.mean().item()

        # ---------------- concat + fuse ----------------
        to_cat = [amt_proj, rel_proj, lvl_emb, sign_emb, delta_emb_f]
        if inj_emb is not None:
            to_cat.append(inj_emb)
        concat = torch.cat(to_cat, dim=-1)  # (N, L, comp_cnt*D)
        # project back to D
        event_feat = self.fuse(concat)      # (N, L, D)

        # ---------------- event transformer ----------------
        # key_padding_mask expects True for positions that are padded
        key_padding_mask_event = evt_mask  # (N, L)
        # protect softmax by using a large negative where pad is True
        event_out = self.event_transformer(event_feat, src_key_padding_mask=key_padding_mask_event)  # (N, L, D)

        # event -> day pooling via attention
        attn_scores = self.event_attention(event_out).squeeze(-1)  # (N, L)
        # mask padded positions
        attn_scores = attn_scores.masked_fill(key_padding_mask_event, float(-1e9))
        attn_weights = F.softmax(attn_scores, dim=-1)  # (N, L)
        day_repr_flat = torch.matmul(attn_weights.unsqueeze(1), event_out).squeeze(1)  # (N, D)

        # ---------------- day->visit aggregation ----------------
        per_bv_days = {}
        for idx, (b, v, d) in enumerate(map_bvd):
            per_bv_days.setdefault((b, v), []).append(idx)

        bv_keys = sorted(per_bv_days.keys(), key=lambda x: (x[0], x[1]))
        # build day sequences for each (b,v)
        day_seq_bv = [torch.stack([day_repr_flat[j] for j in per_bv_days[key]], dim=0) for key in bv_keys]

        num_bv = len(day_seq_bv)
        max_days_in_batch = max((seq.size(0) for seq in day_seq_bv), default=0)
        day_padded = torch.zeros((num_bv, max_days_in_batch, self.D), device=self.device)
        day_mask = torch.ones((num_bv, max_days_in_batch), dtype=torch.bool, device=self.device)
        for i, seq in enumerate(day_seq_bv):
            L = seq.size(0)
            day_padded[i, :L, :] = seq
            day_mask[i, :L] = False

        day_out = self.day_transformer(day_padded, src_key_padding_mask=day_mask)
        day_mask_inv = ~day_mask
        denom = day_mask_inv.sum(dim=1).unsqueeze(-1).clamp(min=1).float()
        visit_repr_flat = (day_out * day_mask_inv.unsqueeze(-1)).sum(dim=1) / denom

        # rebuild per patient visits
        per_b_visits = {}
        for i, key in enumerate(bv_keys):
            b, v = key
            per_b_visits.setdefault(b, []).append((v, i))

        visit_seq_per_patient = []
        for b in range(B):
            visits_for_b = per_b_visits.get(b, [])
            if len(visits_for_b) == 0:
                visit_seq_per_patient.append([])
            else:
                visits_for_b.sort(key=lambda x: x[0])
                vecs = [visit_repr_flat[idx] for (_, idx) in visits_for_b]
                visit_seq_per_patient.append(torch.stack(vecs, dim=0))

        max_visits_in_batch = max((seq.size(0) if len(seq) > 0 else 0 for seq in visit_seq_per_patient), default=0)
        visit_padded = torch.zeros((B, max_visits_in_batch, self.D), device=self.device)
        visit_mask = torch.ones((B, max_visits_in_batch), dtype=torch.bool, device=self.device)
        for b in range(B):
            seq = visit_seq_per_patient[b]
            if len(seq) == 0:
                continue
            L = seq.size(0)
            visit_padded[b, :L, :] = seq
            visit_mask[b, :L] = False

        visit_out = self.visit_transformer(visit_padded, src_key_padding_mask=visit_mask)
        valid_visit_mask = ~visit_mask
        denom_v = valid_visit_mask.sum(dim=1).unsqueeze(-1).clamp(min=1).float()
        patient_repr = (visit_out * valid_visit_mask.unsqueeze(-1)).sum(dim=1) / denom_v
        causal_emb_factual = self.fc_out(patient_repr)

        # 在 factual 路径末尾（patient_repr 计算完之后）
        # print("DEBUG factual patient_repr mean/std:", patient_repr.mean().item(), patient_repr.std().item())
        # print("DEBUG factual patient_repr min/max:", patient_repr.min().item(), patient_repr.max().item())
        # # 也检查 event-level inputs
        # print("DEBUG evt_vals_tensor sample:", evt_vals_tensor.view(-1)[:10].cpu().numpy())
        # print("DEBUG rel_vals_tensor sample:", rel_vals_tensor.view(-1)[:10].cpu().numpy())
        # print("DEBUG lvl_tensor unique (sample):", torch.unique(lvl_tensor).cpu().numpy())
        # print("DEBUG sign_tensor unique (sample):", torch.unique(sign_tensor).cpu().numpy())

        
        # ---------------- COUNTERFACTUAL path (neutralize deltas, keep inj ids) ----------------
        # zero continuous / zero rel / neutral level / neutral sign
        zero_evt_vals = torch.zeros_like(evt_vals_tensor)
        zero_rel_vals = torch.zeros_like(rel_vals_tensor)
        neutral_level = (self.delta_level_emb.num_embeddings - 1) // 2
        lvl_cf_tensor = torch.full_like(lvl_tensor, fill_value=neutral_level)
        sign_cf_tensor = torch.full_like(sign_tensor, fill_value=1)  # mapped 1 => original sign 0

        amt_proj_cf = self.proj_amount(zero_evt_vals)
        rel_proj_cf = self.proj_rel(zero_rel_vals)
        lvl_emb_cf = self.delta_level_emb(lvl_cf_tensor)
        sign_emb_cf = self.delta_sign_emb(sign_cf_tensor)

        # after computing amt_proj_cf, rel_proj_cf, lvl_emb_cf, sign_emb_cf (cf)
        # amt_mean_cf = amt_proj_cf.mean().item()
        # rel_mean_cf = rel_proj_cf.mean().item()
        # lvl_mean_cf = lvl_emb_cf.mean().item()
        # sign_mean_cf = sign_emb_cf.mean().item()

        # print("COMPONENT means (factual vs cf): amt, rel, lvl, sign")
        # print(amt_mean_f, amt_mean_cf, rel_mean_f, rel_mean_cf, lvl_mean_f, lvl_mean_cf, sign_mean_f, sign_mean_cf)

        if self.use_inj and inj_tensor is not None:
            inj_emb_cf = self.inj_item_emb(inj_tensor)
        else:
            inj_emb_cf = None
        
        delta_indicator_cf = torch.zeros_like(rel_vals_tensor)  # (N, L, 1)
        delta_emb_cf = self.delta_emb_layer(delta_indicator_cf)       # (N, L, D)

        to_cat_cf = [amt_proj_cf, rel_proj_cf, lvl_emb_cf, sign_emb_cf, delta_emb_cf]

        # to_cat_cf = [amt_proj_cf, rel_proj_cf, lvl_emb_cf, sign_emb_cf]
        if inj_emb_cf is not None:
            to_cat_cf.append(inj_emb_cf)
        concat_cf = torch.cat(to_cat_cf, dim=-1)
        event_feat_cf = self.fuse(concat_cf)

        # event_feat_diff_mean = (event_feat - event_feat_cf).abs().mean().item()
        # print("event_feat mean absolute diff:", event_feat_diff_mean)

        event_out_cf = self.event_transformer(event_feat_cf, src_key_padding_mask=key_padding_mask_event)
        attn_scores_cf = self.event_attention(event_out_cf).squeeze(-1)
        attn_scores_cf = attn_scores_cf.masked_fill(key_padding_mask_event, float(-1e9))
        attn_weights_cf = F.softmax(attn_scores_cf, dim=-1)
        day_repr_flat_cf = torch.matmul(attn_weights_cf.unsqueeze(1), event_out_cf).squeeze(1)

        # day->visit->patient (cf) reusing per_bv_days / bv_keys maps
        day_seq_bv_cf = [torch.stack([day_repr_flat_cf[j] for j in per_bv_days[key]], dim=0) for key in bv_keys]
        day_padded_cf = torch.zeros((num_bv, max_days_in_batch, self.D), device=self.device)
        day_mask_cf = torch.ones((num_bv, max_days_in_batch), dtype=torch.bool, device=self.device)
        for i, seq in enumerate(day_seq_bv_cf):
            L = seq.size(0)
            day_padded_cf[i, :L, :] = seq
            day_mask_cf[i, :L] = False

        day_out_cf = self.day_transformer(day_padded_cf, src_key_padding_mask=day_mask_cf)
        day_mask_inv_cf = ~day_mask_cf
        denom_cf = day_mask_inv_cf.sum(dim=1).unsqueeze(-1).clamp(min=1).float()
        visit_repr_flat_cf = (day_out_cf * day_mask_inv_cf.unsqueeze(-1)).sum(dim=1) / denom_cf

        visit_seq_per_patient_cf = []
        for b in range(B):
            visits_for_b = per_b_visits.get(b, [])
            if len(visits_for_b) == 0:
                visit_seq_per_patient_cf.append([])
            else:
                visits_for_b.sort(key=lambda x: x[0])
                vecs = [visit_repr_flat_cf[idx] for (_, idx) in visits_for_b]
                visit_seq_per_patient_cf.append(torch.stack(vecs, dim=0))

        visit_padded_cf = torch.zeros((B, max_visits_in_batch, self.D), device=self.device)
        visit_mask_cf = torch.ones((B, max_visits_in_batch), dtype=torch.bool, device=self.device)
        for b in range(B):
            seq = visit_seq_per_patient_cf[b]
            if len(seq) == 0:
                continue
            L = seq.size(0)
            visit_padded_cf[b, :L, :] = seq
            visit_mask_cf[b, :L] = False

        visit_out_cf = self.visit_transformer(visit_padded_cf, src_key_padding_mask=visit_mask_cf)
        valid_visit_mask_cf = ~visit_mask_cf
        denom_v_cf = valid_visit_mask_cf.sum(dim=1).unsqueeze(-1).clamp(min=1).float()
        patient_repr_cf = (visit_out_cf * valid_visit_mask_cf.unsqueeze(-1)).sum(dim=1) / denom_v_cf

        # print("patient_repr factual mean/std/min/max:", patient_repr.mean().item(), patient_repr.std().item(), patient_repr.min().item(), patient_repr.max().item())
        # print("patient_repr cf      mean/std/min/max:", patient_repr_cf.mean().item(), patient_repr_cf.std().item(), patient_repr_cf.min().item(), patient_repr_cf.max().item())
        # print("patient_repr abs mean diff:", (patient_repr - patient_repr_cf).abs().mean().item())

        causal_emb_cf = self.fc_out(patient_repr_cf)

        # print("DEBUG cf patient_repr mean/std:", patient_repr_cf.mean().item(), patient_repr_cf.std().item())
        # print("DEBUG cf patient_repr min/max:", patient_repr_cf.min().item(), patient_repr_cf.max().item())
        # print("DEBUG lvl_cf_tensor unique:", torch.unique(lvl_cf_tensor).cpu().numpy())
        # print("DEBUG sign_cf_tensor unique:", torch.unique(sign_cf_tensor).cpu().numpy())


        # aux stats
        mean_delta_rel = []
        for b in range(B):
            vals = []
            for v in batch_delta_rels[b]:
                for d in v:
                    vals += list(d)
            mean_delta_rel.append(float(sum(vals)) / max(1.0, len(vals)) if len(vals) > 0 else 0.0)
        mean_delta_rel = torch.tensor(mean_delta_rel, device=self.device, dtype=torch.float)
        aux = {'mean_delta_rel': mean_delta_rel}

        # print("patient_repr diff:", (patient_repr - patient_repr_cf).abs().mean().item())
        # print("causal_emb diff:", (causal_emb_factual - causal_emb_cf).abs().mean().item())
        # print(f"{(causal_emb_factual - causal_emb_cf).abs().mean():.10f}")

        return causal_emb_factual, causal_emb_cf, aux



class DeviationCorrectionLayer(nn.Module):
    """
    将 causal_emb 投影到 label_size，并乘以可学习缩放 alpha 做 logits 校正
    """
    def __init__(self, embedding_dim, label_size, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(embedding_dim, label_size)
        self.alpha = nn.Parameter(torch.zeros(label_size))  # 初始化为 0，保证初期不改变 logits
        self.dropout = nn.Dropout(dropout)

    def forward(self, logits, causal_emb):
        """
        logits: (B, label_size)
        causal_emb: (B, D)
        """
        bias = self.proj(self.dropout(causal_emb))  # (B, label_size)
        scaled = bias * (self.alpha.unsqueeze(0))   # (B, label_size)
        corrected = logits + scaled
        return corrected

# ----------------------------
#  修改后的 Base2_1，集成上面模块
# ----------------------------
class DeviCare(nn.Module):
    def __init__(
            self,
            Tokenizers_visit_event,
            Tokenizers_monitor_event,
            output_size,
            device,
            embedding_dim=128,
            dropout=0.5,
            trans_num_heads=4,
            trans_num_layers=4,
            num_delta_levels=9
    ):
        super(DeviCare, self).__init__()
        self.embedding_dim = embedding_dim
        self.visit_event_token = Tokenizers_visit_event
        self.monitor_event_token = Tokenizers_monitor_event

        self.feature_visit_evnet_keys = list(Tokenizers_visit_event.keys())
        self.feature_monitor_event_keys = list(Tokenizers_monitor_event.keys())
        self.dropout = nn.Dropout(p=dropout)

        self.num_inj_items = len(Tokenizers_monitor_event['inj_item'].vocabulary)

        self.device = device

        # embedding modules for visit/monitor categorical tokens (unchanged)
        self.embeddings = nn.ModuleDict()
        for feature_key in self.feature_visit_evnet_keys:
            tokenizer = self.visit_event_token[feature_key]
            self.embeddings[feature_key] = nn.Embedding(
                tokenizer.get_vocabulary_size(),
                self.embedding_dim,
                padding_idx=tokenizer.get_padding_index()
            )
        for feature_key in self.feature_monitor_event_keys:
            tokenizer = self.monitor_event_token[feature_key]
            self.embeddings[feature_key] = nn.Embedding(
                tokenizer.get_vocabulary_size(),
                self.embedding_dim,
                padding_idx=tokenizer.get_padding_index()
            )

        # GRUs similar to your original design
        self.visit_gru = nn.ModuleDict()
        for feature_key in self.feature_visit_evnet_keys:
            self.visit_gru[feature_key] = nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
        for feature_key in self.feature_monitor_event_keys:
            self.visit_gru[feature_key] = nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
        # numeric ones
        for feature_key in ['weight', 'age']:
            self.visit_gru[feature_key] = nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        self.monitor_gru = nn.ModuleDict()
        for feature_key in self.feature_monitor_event_keys:
            self.monitor_gru[feature_key] = nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        # self.event_fuse = nn.ModuleDict()
        # self.event_attn = nn.ModuleDict()

        # for feature_key1, _ in list(zip(*[iter(self.feature_monitor_event_keys)] * 2)):
        #     self.event_fuse[feature_key1] = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        #     self.event_attn[feature_key1] = nn.Linear(self.embedding_dim, 1)

        self.fc_age = nn.Linear(1, self.embedding_dim)
        self.fc_weight = nn.Linear(1, self.embedding_dim)

        # compute item_num as before (monitor keys half are value keys)
        item_num = int(len(self.feature_monitor_event_keys) / 2) + 3

        # The original patient MLP (we will append causal_emb to patient_emb_list before this fc)
        self.fc_patient = nn.Sequential(
            nn.ReLU(),
            nn.Linear(item_num * self.embedding_dim + self.embedding_dim, output_size)  # note + causal_emb dim
        )

        # self.proj_for_gate_layers = nn.Sequential(
        #     nn.Linear(self.embedding_dim * 5, self.embedding_dim),
        #     nn.ReLU()
        # )

        self.proj_for_gate_layers = nn.Linear(self.embedding_dim * 5, self.embedding_dim)

        # ----- 新增：因果模块 -----
        self.causal_encoder = CausalDeltaTransformer4DDynamic(
            embedding_dim=self.embedding_dim,
            num_delta_levels=num_delta_levels,
            inj_item_tokenizer=self.monitor_event_token['inj_item'],
            device=self.device,
            dropout=dropout,
            nhead=trans_num_heads,
            event_transformer_layers=trans_num_layers,
            day_transformer_layers=trans_num_layers,
            visit_transformer_layers=trans_num_layers
        )
        # the gate uses visit-level representation from existing patient_emb_list -- for simplicity we compute gate using pooled patient_emb
        self.causal_gate = CausalGate(input_dim=self.embedding_dim, hidden_dim=self.embedding_dim)
        self.deviation_correction = DeviationCorrectionLayer(self.embedding_dim, output_size, dropout=dropout)
        # --------------------------

    # 你原来的 nested->tensor utilities 保留在 encoder 中；这里我们主要负责拼接和调用
    def forward(self, batch_data, return_aux=False):
        """
        batch_data: dict with keys (as you specified)
        returns: corrected_logits (B, label_size)
                 if return_aux: also return aux dict with causal_loss, gate_mean, causal_embs
        """
        batch_size = len(batch_data['visit_id'])
        patient_emb_list = []

        # ----------------------------
        #  处理 monitor (lab, inj) 部分（基本沿用你原来的流程）
        # ----------------------------
        # feature_paris logic: your code groups monitor keys in pairs (lab item & lab flag / inj_item & inj_amt)
        feature_paris = list(zip(*[iter(self.feature_monitor_event_keys)] * 2))
        for feature_key1, feature_key2 in feature_paris:
            monitor_emb_list = []
            for patient in range(batch_size):
                x1 = self.monitor_event_token[feature_key1].batch_encode_3d(
                    batch_data[feature_key1][patient], max_length=(400, 1024)
                )
                x1 = torch.tensor(x1, dtype=torch.long, device=self.device)
                x2 = self.monitor_event_token[feature_key2].batch_encode_3d(
                    batch_data[feature_key2][patient], max_length=(400, 1024)
                )
                x2 = torch.tensor(x2, dtype=torch.long, device=self.device)

                x1 = self.dropout(self.embeddings[feature_key1](x1))
                x2 = self.dropout(self.embeddings[feature_key2](x2))

                # x = torch.cat([x1, x2], dim=-1)
                # x = self.event_fuse[feature_key1](x)

                # score = self.event_attn[feature_key1](x)              # (V, D, E, 1)
                # weight = torch.softmax(score, dim=2)    # event dim
                # x = (weight * x).sum(dim=2)             # (V, D, D)

                x = torch.mul(x1, x2)
                x = torch.sum(x, dim=2)
                monitor_emb_list.append(x)

            aggregated_monitor_tensor, lengths = aggregate_tensors(monitor_emb_list, self.device)
            output, hidden = self.monitor_gru[feature_key1](aggregated_monitor_tensor)
            max_len = max([x.size(1) for x in monitor_emb_list])
            split_outputs = split_tensor(output, lengths, max_len)
            visit_emb_list = extract_and_transpose(split_outputs)
            aggregated_visit_tensor, lengths = aggregate_tensors(visit_emb_list, self.device)
            output, hidden = self.visit_gru[feature_key1](aggregated_visit_tensor)
            patient_emb_list.append(hidden.squeeze(dim=0))

        # ----------------------------
        #  处理 visit-level categorical keys (conditions, procedures, drugs_hist)
        # ----------------------------
        for feature_key in self.feature_visit_evnet_keys:
            x = self.visit_event_token[feature_key].batch_encode_3d(
                batch_data[feature_key]
            )
            x = torch.tensor(x, dtype=torch.long, device=self.device)
            x = self.dropout(self.embeddings[feature_key](x))
            x = torch.sum(x, dim=2)
            output, hidden = self.visit_gru[feature_key](x)
            patient_emb_list.append(hidden.squeeze(dim=0))

        # ----------------------------
        #  将已有 patient_emb_list 拼接成一个 pooled patient representation
        # ----------------------------
        # patient_emb_list elements are (B, D)
        patient_emb = torch.cat(patient_emb_list, dim=-1)  # (B, num_parts*D)
        # 为 gate 取一个 visit-level baseline向量：对 patient_emb 做一个投影到 embedding_dim
        # 先将 patient_emb 映射到 embedding_dim 以便与 causal_emb 对齐（供 gate 使用）
        # proj_for_gate = nn.Linear(patient_emb.size(-1), self.embedding_dim).to(self.device)
        # visit_level_repr = F.relu(proj_for_gate(patient_emb))  # (B, embedding_dim)

        visit_level_repr = F.relu(self.proj_for_gate_layers(patient_emb))

        # ----------------------------
        #  因果编码（factual 与 counterfactual） -> causal_emb_factual, causal_emb_cf
        # ----------------------------

        causal_emb_factual, causal_emb_cf, aux_stats = self.causal_encoder(
            batch_data.get('amount_conts', [[]]*batch_size),
            batch_data.get('delta_rels', [[]]*batch_size),
            batch_data.get('inj_amt_levels', [[]]*batch_size),
            batch_data.get('delta_signs', [[]]*batch_size),
            batch_data.get('inj_item', [[]]*batch_size)
        )  # both (B, D)

        # ----------------------------
        #  因果门控：以 visit_level_repr 与 mean_delta_rel 产生 gate
        # ----------------------------
        # aux_stats['mean_delta_rel'] shape (B,) -> convert to (B,1)
        delta_stat = aux_stats['mean_delta_rel'].unsqueeze(-1)  # (B,1)
        gate = self.causal_gate(visit_level_repr, delta_stat)  # (B,1), scalar in 0..1 per patient

        # 将 causal_emb_factual append 到 patient_emb_list（作为额外表示）
        # 我们还可以按 gate 调制 causal_emb_factual：causal_emb_effect = gate * causal_emb_factual
        causal_effect_emb = causal_emb_factual * gate  # broadcasting (B,D)
        patient_emb_list.append(causal_effect_emb)

        # 再拼一次最终 patient_emb（包含 causal）
        final_patient_emb = torch.cat(patient_emb_list, dim=-1)  # (B, big_dim + D)
        logits = self.fc_patient(final_patient_emb)  # (B, label_size)  # 注意 fc_patient 构造时已包含 causal dim

        # ----------------------------
        #  偏差矫正（在 logits 上微调）
        # ----------------------------
        corrected_logits = self.deviation_correction(logits, causal_emb_factual)

        # ----------------------------
        #  计算因果一致性损失（causal consistency loss）
        #  使得当 delta --> 0 时 factual 与 counterfactual 接近；
        #  当 delta 很大时，允许差距大。用 gate 作为加权项
        #  loss_c = mean( gate * ||causal_factual - causal_cf||^2 )
        # ----------------------------
        gate_detached = gate.detach().squeeze(-1)

        diff = (causal_emb_factual - causal_emb_cf).pow(2).mean(dim=-1) # (B,)
        causal_consistency_loss = (gate_detached * diff).mean()  # scalar

        aux = {
            'causal_consistency_loss': causal_consistency_loss,
            'gate_mean': gate.mean().item(),
            'causal_emb_factual': causal_emb_factual.detach(),
            'causal_emb_cf': causal_emb_cf.detach(),
            'mean_delta_rel': aux_stats['mean_delta_rel'].detach()
        }

        if return_aux:
            return corrected_logits, aux
        else:
            return corrected_logits

