import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from pyhealth.tokenizer import Tokenizer

def aggregate_tensors_moniter_event(tensors, device):
    """
    将多个张量聚合到最大长度
    :param tensors: list of tensors
    :return: 聚合后的张量, 每个batch的长度
    """
    max_len_moniter = max([x.size(1) for x in tensors])
    max_len_event = max([x.size(2) for x in tensors])
    padded_inputs = []
    lengths = []

    for x in tensors:
        lengths.append(x.size(0))
        padding_event = torch.zeros(x.size(0), x.size(1), max_len_event - x.size(2), x.size(3)).to(device)
        padded_event = torch.cat((x, padding_event), dim=2)
        padding_moniter = torch.zeros(padded_event.size(0), max_len_moniter - padded_event.size(1), padded_event.size(2), padded_event.size(3)).to(device)
        padded_moniter = torch.cat((padded_event, padding_moniter), dim=1)
        padded_inputs.append(padded_moniter)

    aggregated_tensor = torch.cat(padded_inputs, dim=0)
    return aggregated_tensor, lengths


def aggregate_tensors_event(tensors, device):
    """
    将多个变长张量填充到相同长度，并拼接成一个大 Batch
    :param tensors: list of [B_i, L_i, D] （每个张量有自己的 Batch 数和序列长度）
    :return: 
        aggregated: [总B, max_L, D] 
        batch_sizes: list of B_i （用于还原时切分）
        lengths: list of L_i （用于还原时截断）
    """
    max_len = max([x.size(1) for x in tensors])  # 找最大序列长度
    batch_sizes = []
    lengths = []
    padded_list = []

    for x in tensors:
        B, L, D = x.shape
        batch_sizes.append(B)
        lengths.append(L)

        if L < max_len:
            # 在序列维度（dim=1）上补零，Batch 和 Dim 不变
            padding = torch.zeros(B, max_len - L, D, device=device)
            x_padded = torch.cat([x, padding], dim=1)
        else:
            x_padded = x
        padded_list.append(x_padded)

    aggregated = torch.cat(padded_list, dim=0)  # 沿 Batch 维度拼接
    return aggregated, batch_sizes, lengths

def reverse_aggregate(aggregated, batch_sizes, lengths):
    """
    将 Transformer 处理后的填充张量，还原成原始的变长列表
    :param aggregated: [总B, max_L, D] (Transformer 输出)
    :param batch_sizes: list of int (每个原始张量的Batch数)
    :param lengths: list of int (每个原始张量的序列长度)
    :return: list of [B_i, L_i, D] (还原后的变长张量列表)
    """
    result = []
    idx = 0
    for B, L in zip(batch_sizes, lengths):
        # 1. 切出属于这个原始张量的 Batch 部分
        batch_slice = aggregated[idx:idx + B]  # [B, max_L, D]
        # 2. 截断掉填充的 Padding（还原为原始长度 L）
        original = batch_slice[:, :L, :]       # [B, L, D]
        result.append(original)
        idx += B
    return result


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

def perturb_delta_levels(data, mode):
    """
    递归遍历嵌套列表，将底层的 0,1,2,3 按实验要求替换
    data: 可以是任意嵌套的 list，底层的元素是 int 或 str
    mode: 'B', 'C', 'D' 或 None（原始）
    """

    if isinstance(data, list):
        return [perturb_delta_levels(item, mode) for item in data]
    
    if isinstance(data, str):
        if data.isdigit():
            val = int(data)
            is_str = True
        else:
            return data
    elif isinstance(data, int):
        val = data
        is_str = False
    else:
        return data


    if mode == 'B':          # 弱化偏差：0 -> 1
        new_val = 1 if val == 0 else val
    elif mode == 'C':        # 消除偏差：0,1 -> 2
        new_val = 2 if val in [0, 1] else val
    elif mode == 'D':        # 放大偏差：1 -> 0
        new_val = 0 if val == 1 else val
    else:                    # 原始基线，不动
        new_val = val


    return str(new_val) if is_str else new_val

def perturb_delta_signs(data, mode):
    """
    递归遍历嵌套列表，将底层的 0,1,2,3 按实验要求替换
    data: 可以是任意嵌套的 list，底层的元素是 int 或 str
    mode: 'B', 'C', 'D' 或 None（原始）
    """

    if isinstance(data, list):
        return [perturb_delta_signs(item, mode) for item in data]
    

    if isinstance(data, str):

        if data.isdigit():
            is_str = True
        else:
            return data
    elif isinstance(data, int):
        is_str = False
    else:

        return data
    if mode == 'A':
        new_val = 1
    elif mode == 'B':
        new_val = 2
    elif mode == 'C':
        new_val = 0


    return str(new_val) if is_str else new_val

def perturb_cont_level(data, mode):
    """
    递归遍历嵌套列表，将底层的 0,1,2,3 按实验要求替换
    data: 可以是任意嵌套的 list，底层的元素是 int 或 str
    mode: 'B', 'C', 'D' 或 None（原始）
    """

    if isinstance(data, list):
        return [perturb_cont_level(item, mode) for item in data]
    

    if isinstance(data, str):

        if data.isdigit():
            is_str = True
        else:
            return data
    elif isinstance(data, int):
        is_str = False
    else:

        return data
    if mode == 'A':
        new_val = 9
    elif mode == 'B':
        new_val = 0


    return str(new_val) if is_str else new_val

class LinearAttentionPooling(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.score_proj = nn.Linear(dim, 1, bias=True)
        
    def forward(self, x1, x2, x3_emb):

        x_a = torch.mul(x1, x2)
        x_b = torch.mul(x1, x3_emb)
        x = x_a + x_b  # [B, T, N, D]

        raw_scores = self.score_proj(x3_emb)  # [B, T, N, 1]

        attn_weights = F.softmax(raw_scores, dim=2)  # [B, T, N, 1]

        output = torch.sum(attn_weights * x, dim=2)  # [B, T, D]
        
        return output, attn_weights  # 返回权重方便你监控

class DoseGuidedTransformerAggregation(nn.Module):
    def __init__(self, embedding_dim=128, nhead=4, dim_feedforward=128, dropout=0.1):
        super().__init__()

        self.transformer_encoder = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True 
        )
        

        self.dose_score_proj = nn.Linear(embedding_dim, 1, bias=True)
        
        self.norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, x1, x2, x3_emb):
        """
        x1: item_id 嵌入 [B, T, N, D]
        x2: 特征A/B 嵌入 [B, T, N, D]
        x3_emb: 剂量差异嵌入 [B, T, N, D]
        """
        B, T, N, D = x1.shape
        
        x_a = torch.mul(x1, x2)
        x_b = torch.mul(x1, x3_emb)
        x = x_a + x_b  # [B, T, N, D]
        x_reshaped = x.view(B * T, N, D)
        
        x_enhanced = self.transformer_encoder(x_reshaped)  # [B*T, N, D]
        
        x_enhanced = x_enhanced.view(B, T, N, D)
        raw_scores = self.dose_score_proj(x3_emb)  # [B, T, N, 1]
        
        attn_weights = F.softmax(raw_scores, dim=2)  # [B, T, N, 1]
        weighted_x = attn_weights * x_enhanced  # [B, T, N, D]
        
        output = torch.sum(weighted_x, dim=2)  # [B, T, D]
        
        return output, attn_weights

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

class DeviationEffectRegulator(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, base_repr, delta_repr):
        x = torch.cat(
            [base_repr, delta_repr],
            dim=-1
        )
        return self.net(x)


class DeviationCorrectionLayer(nn.Module):
    def __init__(self, embedding_dim, label_size):
        super().__init__()

        self.proj = nn.Linear(
            embedding_dim,
            label_size
        )

        self.alpha = nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, logits, causal_emb):

        bias = self.proj(causal_emb)

        # normalize correction magnitude
        bias = bias / (
            bias.detach().abs().mean(dim=-1, keepdim=True) + 1e-6
        )

        correction = self.alpha * bias

        corrected = logits + correction

        return corrected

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

        item_num = 10

        self.fc_patient_a = nn.Sequential(
            nn.ReLU(),
            nn.Linear(item_num * self.embedding_dim, output_size)
        )

        self.proj_for_gate_layers = nn.Linear(self.embedding_dim * 5, self.embedding_dim)
        self.effect_regulator = DeviationEffectRegulator(embedding_dim=self.embedding_dim)
        self.deviation_correction = DeviationCorrectionLayer(self.embedding_dim, output_size)
        

        self.aggregation = DoseGuidedTransformerAggregation(embedding_dim=self.embedding_dim, nhead=trans_num_heads, dim_feedforward=self.embedding_dim, dropout=dropout)

    def _encode_feature(self, data, key, max_length=(400, 1024)):
        """将原始数据编码为Tensor，消除重复的batch_encode_3d调用"""
        encoded = self.monitor_event_token[key].batch_encode_3d(data, max_length=max_length)
        return torch.tensor(encoded, dtype=torch.long, device=self.device)


    def _prepare_patient_inputs(self, batch_data, patient, fk1, fk2, fk3, is_counterfactual):

        x1_data = batch_data[fk1][patient]
        x2_data = batch_data[fk2][patient]
        x3_data = batch_data[fk3][patient]


        if is_counterfactual:
            # 剂量等级替换为原始剂量
            if fk2 == 'inj_amt_levels':
                x2_data = batch_data['inj_org_amt_levels'][patient]
            
            # 方向符号扰动
            if fk2 == 'delta_signs':
                x2_data = perturb_delta_signs(x2_data, mode='A')
            
            if fk3 == 'amount_delta_levels':
                x3_data = perturb_delta_levels(x3_data, mode='C')

        # 4. 统一编码为Tensor
        x1 = self._encode_feature(x1_data, fk1)
        x2 = self._encode_feature(x2_data, fk2)
        x3 = self._encode_feature(x3_data, fk3)

        return x1, x2, x3



    def forward(self, batch_data):

        batch_size = len(batch_data['visit_id'])
        patient_emb_list = []

        feature_paris = list(zip(*[iter(self.feature_monitor_event_keys)] * 2))
        for feature_key1, feature_key2 in feature_paris[:2]:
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

        for feature_key in self.feature_visit_evnet_keys:
            x = self.visit_event_token[feature_key].batch_encode_3d(
                batch_data[feature_key]
            )
            x = torch.tensor(x, dtype=torch.long, device=self.device)
            x = self.dropout(self.embeddings[feature_key](x))
            x = torch.sum(x, dim=2)
            output, hidden = self.visit_gru[feature_key](x)
            patient_emb_list.append(hidden.squeeze(dim=0))

        add_keys = [('inj_item', 'inj_amt_levels', 'amount_cont_levels'), ('inj_item', 'delta_signs', 'amount_delta_levels')]

        for status in ['factual', 'counterfactual']:
            is_counterfactual = (status == 'counterfactual')
            for feature_key1, feature_key2, feature_key3 in add_keys:
                monitor_emb_list = []
                for patient in range(batch_size):

                    x1, x2, x3 = self._prepare_patient_inputs(
                        batch_data, patient, feature_key1, feature_key2, feature_key3, is_counterfactual
                    )

                    x1 = self.dropout(self.embeddings[feature_key1](x1))
                    x2 = self.dropout(self.embeddings[feature_key2](x2))
                    x3 = self.dropout(self.embeddings[feature_key3](x3))

                    x, attn_weights = self.aggregation(x1, x2, x3)

                    monitor_emb_list.append(x)
                aggregated_monitor_tensor, lengths = aggregate_tensors(monitor_emb_list, self.device)

                output, hidden = self.monitor_gru[feature_key3](aggregated_monitor_tensor)
                max_len = max([x.size(1) for x in monitor_emb_list])
                split_outputs = split_tensor(output, lengths, max_len)
                visit_emb_list = extract_and_transpose(split_outputs)
                aggregated_visit_tensor, lengths = aggregate_tensors(visit_emb_list, self.device)
                output, hidden = self.visit_gru[feature_key3](aggregated_visit_tensor)
                patient_emb_list.append(hidden.squeeze(dim=0))


        base_emb_list = patient_emb_list[:5]

        dosage_emb_list = patient_emb_list[5:]

        patient_emb = torch.cat(base_emb_list, dim=-1)  # (B, num_parts*D)
        

        base_level_repr = F.relu(self.proj_for_gate_layers(patient_emb))

        delta_repr = dosage_emb_list[0] + dosage_emb_list[1] - dosage_emb_list[2] - dosage_emb_list[3]
        gate = self.effect_regulator(base_level_repr, delta_repr)

        dosage_effect_emb = gate * (dosage_emb_list[0] + dosage_emb_list[1])
        patient_emb_list.append(dosage_effect_emb)
        final_patient_emb = torch.cat(patient_emb_list, dim=-1)  # (B, big_dim + D)
        logits = self.fc_patient_a(final_patient_emb)  # (B, label_size)


        corrected_logits = self.deviation_correction(logits, dosage_effect_emb)

        return corrected_logits

