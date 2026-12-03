import os, copy, warnings, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, precision_recall_curve)
from sklearn.manifold import TSNE
from torch_geometric.nn import GATConv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('default')

ABLATION = dict(use_path=True, use_mi=True, use_ortho=True)


# ==================== 全局随机种子 ====================
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== 1. 数据加载与预处理 ====================
def gip_kernel_similarity(adj_matrix, gamma=1.0):
    if isinstance(adj_matrix, pd.DataFrame):
        adj_matrix = adj_matrix.values
    dist_sq = squareform(pdist(adj_matrix, metric='sqeuclidean'))
    return np.exp(-gamma * dist_sq)


def row_normalize_sim(S, topk=None):
    """相似度矩阵行归一化 + 可选 Top-k 稀疏化(去噪)"""
    S = S.copy()
    np.fill_diagonal(S, 0.0)  # 去掉自环,避免节点只与自己相似
    if topk is not None and topk < S.shape[1]:
        # 每行只保留 topk 个最大相似度
        idx = np.argsort(-S, axis=1)[:, :topk]
        mask = np.zeros_like(S, dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        S = S * mask
    # 行归一化到 [0,1]
    row_sum = S.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return S / row_sum


def sim(path='data/'):
    MD = np.array(pd.read_csv(path + 'MD_adjacency_matrix.csv', header=None, index_col=False, skiprows=1).iloc[:, 1:])
    MG = np.array(pd.read_csv(path + 'MG_adjacency_matrix.csv', header=None, index_col=False, skiprows=1).iloc[:, 1:])
    DG = np.array(pd.read_csv(path + 'DG_adjacency_matrix.csv', header=None, index_col=False, skiprows=1).iloc[:, 1:])
    # 【改】三路都做双 GIP 融合,提升初始特征质量
    SM = 0.5 * (gip_kernel_similarity(MD) + gip_kernel_similarity(MG))
    SG = 0.5 * (gip_kernel_similarity(MG.T) + gip_kernel_similarity(DG.T))
    SD = 0.5 * (gip_kernel_similarity(MD.T) + gip_kernel_similarity(DG))
    return SM, SD, SG


def load_data(path='data/'):
    print("加载关联矩阵...")
    read = lambda f: np.array(pd.read_csv(path + f, header=None, index_col=False, skiprows=1).iloc[:, 1:])
    CD, CM, CR = read('CD_adjacency_matrix.csv'), read('CM_adjacency_matrix.csv'), read('CR_adjacency_matrix.csv')
    MD, MG, MR = read('MD_adjacency_matrix.csv'), read('MG_adjacency_matrix.csv'), read('MR_adjacency_matrix.csv')
    DR, DG, GR = read('DR_adjacency_matrix.csv'), read('DG_adjacency_matrix.csv'), read('GR_adjacency_matrix.csv')
    GG, RR = read('GG_adjacency_matrix.csv'), read('RR_adjacency_matrix.csv')
    SC_raw = np.array(pd.read_csv(path + 'SC_matrix.csv', header=None))
    SR_raw = np.array(pd.read_csv(path + 'SR_matrix.csv', header=None))
    SM, SD, SG = sim(path)

    # 【改】SC/SR 也做 GIP 核融合:原始矩阵 + 其转置的 GIP
    SC_gip = 0.5 * (gip_kernel_similarity(SC_raw) + gip_kernel_similarity(SC_raw.T))
    SR_gip = 0.5 * (gip_kernel_similarity(SR_raw) + gip_kernel_similarity(SR_raw.T))
    SC = 0.5 * (SC_raw + SC_gip)
    SR = 0.5 * (SR_raw + SR_gip)

    edge_data = {'C_M': CM, 'C_D': CD, 'C_R': CR, 'M_R': MR, 'M_D': MD, 'M_G': MG,
                 'D_R': DR, 'D_G': DG, 'G_R': GR, 'G_G': GG, 'R_R': RR}
    all_edges = dict(edge_data)
    for rel, mat in list(edge_data.items()):
        src, dst = rel.split('_')
        rev = f"{dst}_{src}"
        if rev not in all_edges:
            all_edges[rev] = mat.T
    # 【改】相似度矩阵 Top-k 稀疏化 + 行归一化(去噪)
    similarity_matrices = {
        'C': row_normalize_sim(SC, topk=min(30, SC.shape[1])),
        'R': row_normalize_sim(SR, topk=min(30, SR.shape[1])),
        'M': row_normalize_sim(SM, topk=min(30, SM.shape[1])),
        'D': row_normalize_sim(SD, topk=min(20, SD.shape[1])),
        'G': row_normalize_sim(SG, topk=min(30, SG.shape[1])),
    }
    print(f"  总关系数: {len(all_edges)}")
    return all_edges, similarity_matrices


class DataPreprocessor:
    NODE_ORDER = ['C', 'M', 'D', 'R', 'G']

    def __init__(self, edge_data, similarity_matrices):
        self.edge_data = edge_data
        self.similarity_matrices = similarity_matrices
        self.node_counts = {k: v.shape[0] for k, v in similarity_matrices.items()}
        self.total_nodes = sum(self.node_counts.values())
        self.node_type_offsets = {}
        acc = 0
        for nt in self.NODE_ORDER:
            self.node_type_offsets[nt] = acc
            acc += self.node_counts[nt]
        self.input_dims = {k: v.shape[1] for k, v in similarity_matrices.items()}

        # 【改】预计算:哪些 circRNA / drug 在正样本中出现过(用于负例过滤)
        cr = self.edge_data['C_R']
        self.active_c = np.where(cr.sum(axis=1) > 0)[0]
        self.active_r = np.where(cr.sum(axis=0) > 0)[0]

    def prepare_graph_data(self, device):
        sim_tensors = {k: torch.FloatTensor(v).to(device) for k, v in self.similarity_matrices.items()}
        edge_index_dict = {}
        for rel, mat in self.edge_data.items():
            if mat is None or mat.size == 0:
                continue
            src, dst = rel.split('_')
            rows, cols = np.where(mat > 0)
            if len(rows) == 0:
                continue
            ei = torch.stack([
                torch.tensor(rows, dtype=torch.long) + self.node_type_offsets[src],
                torch.tensor(cols, dtype=torch.long) + self.node_type_offsets[dst],
            ], dim=0).to(device)
            edge_index_dict[rel] = ei
        all_pos_cr = np.argwhere(self.edge_data['C_R'] > 0)
        print(f"  C-R 正样本总数: {len(all_pos_cr)}")
        print(f"  C 活跃节点: {len(self.active_c)} / {self.node_counts['C']} | "
              f"R 活跃节点: {len(self.active_r)} / {self.node_counts['R']}")
        return sim_tensors, edge_index_dict, all_pos_cr

    def sample_negatives(self, num_neg, seed):
        rng = np.random.RandomState(seed)
        cr = self.edge_data['C_R']
        negs, attempts = [], 0
        max_attempts = max(num_neg * 100, 50000)
        active_c_set = set(self.active_c.tolist())
        active_r_set = set(self.active_r.tolist())

        while len(negs) < num_neg and attempts < max_attempts:
            c = rng.randint(0, self.node_counts['C'])
            r = rng.randint(0, self.node_counts['R'])
            # 过滤:cr==0 且 (c 或 r 至少一个活跃),避免采到全孤立对
            if cr[c, r] == 0 and (c in active_c_set or r in active_r_set):
                negs.append([c, r])
            attempts += 1
        assert len(negs) == num_neg, (
            f"负采样不足: 需 {num_neg}, 实 {len(negs)}, 尝试 {attempts}。"
        )
        return np.array(negs)

    def build_global_negative_pool(self, num_neg, seed=2024):
        return self.sample_negatives(num_neg, seed=seed)


# ==================== 2. 模型组件 ====================
class HeterogeneousPathAware(nn.Module):
    PATHS = ['CMR', 'CDR', 'CR']

    def __init__(self, hidden_dim, num_rel_types=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rel_embedding = nn.Embedding(num_rel_types, hidden_dim)
        self.path_projs = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for name in self.PATHS
        })
        self.path_attn = nn.ModuleDict({
            'C': nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(),
                               nn.Linear(hidden_dim // 2, 1)),
            'R': nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(),
                               nn.Linear(hidden_dim // 2, 1)),
        })
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)
        )

    @staticmethod
    def _scatter_mean(x_src, idx_dst, N):
        H = x_src.size(1)
        out = torch.zeros(N, H, device=x_src.device)
        cnt = torch.zeros(N, 1, device=x_src.device)
        out.index_add_(0, idx_dst, x_src)
        cnt.index_add_(0, idx_dst, torch.ones_like(x_src[:, :1]))
        return out / cnt.clamp(min=1.0)

    def _two_hop_context(self, x, ei_a, ei_b, N, name='', rel_a=None, rel_b=None):
        if ei_a is None or ei_b is None or ei_a.numel() == 0 or ei_b.numel() == 0:
            return None
        x_a = x[ei_a[0]]
        if rel_a is not None:
            x_a = x_a + self.rel_embedding(rel_a)
        mid_agg = self._scatter_mean(x_a, ei_a[1], N)
        x_b = mid_agg[ei_b[0]]
        if rel_b is not None:
            x_b = x_b + self.rel_embedding(rel_b)
        dst_ctx = self._scatter_mean(x_b, ei_b[1], N)
        return dst_ctx

    def forward(self, x, ei_dict, node_offsets, node_counts, rel_ids=None):
        N = x.size(0)
        H = self.hidden_dim
        device = x.device
        c_off, r_off = node_offsets['C'], node_offsets['R']
        c_cnt, r_cnt = node_counts['C'], node_counts['R']
        c_idx = torch.arange(c_off, c_off + c_cnt, device=device)
        r_idx = torch.arange(r_off, r_off + r_cnt, device=device)

        if rel_ids is None:
            rel_ids = {}

        def get_rel_tensor(rel_name, length, device, offset=0):
            rid = rel_ids.get(rel_name, 0) + offset
            return torch.full((length,), rid, dtype=torch.long, device=device)

        def rev(ei):
            return ei.flip(0) if ei is not None and ei.numel() > 0 else None

        ctx_list, ctx_names = [], []

        if 'C_M' in ei_dict and 'M_R' in ei_dict:
            ei_CM, ei_MR = ei_dict['C_M'], ei_dict['M_R']
            r_cmr = self._two_hop_context(
                x, ei_CM, ei_MR, N, name='CMR/R',
                rel_a=get_rel_tensor('C_M', ei_CM.size(1), device),
                rel_b=get_rel_tensor('M_R', ei_MR.size(1), device)
            )
            ei_RM, ei_MC = rev(ei_MR), rev(ei_CM)
            c_cmr = self._two_hop_context(
                x, ei_RM, ei_MC, N, name='CMR/C',
                rel_a=get_rel_tensor('M_R', ei_RM.size(1), device, offset=5),
                rel_b=get_rel_tensor('C_M', ei_MC.size(1), device, offset=5)
            )
            if r_cmr is not None and c_cmr is not None:
                ctx_list.append((c_cmr, r_cmr)); ctx_names.append('CMR')

        if 'C_D' in ei_dict and 'D_R' in ei_dict:
            ei_CD, ei_DR = ei_dict['C_D'], ei_dict['D_R']
            r_cdr = self._two_hop_context(
                x, ei_CD, ei_DR, N, name='CDR/R',
                rel_a=get_rel_tensor('C_D', ei_CD.size(1), device),
                rel_b=get_rel_tensor('D_R', ei_DR.size(1), device)
            )
            ei_RD, ei_DC = rev(ei_DR), rev(ei_CD)
            c_cdr = self._two_hop_context(
                x, ei_RD, ei_DC, N, name='CDR/C',
                rel_a=get_rel_tensor('D_R', ei_RD.size(1), device, offset=5),
                rel_b=get_rel_tensor('C_D', ei_DC.size(1), device, offset=5)
            )
            if r_cdr is not None and c_cdr is not None:
                ctx_list.append((c_cdr, r_cdr)); ctx_names.append('CDR')

        if 'C_R' in ei_dict and ei_dict['C_R'].numel() > 0:
            ei_CR = ei_dict['C_R']
            x_a = x[ei_CR[0]] + self.rel_embedding(
                get_rel_tensor('C_R', ei_CR.size(1), device))
            r_cr = self._scatter_mean(x_a, ei_CR[1], N)
            x_b = x[ei_CR[1]] + self.rel_embedding(
                get_rel_tensor('C_R', ei_CR.size(1), device, offset=5))
            c_cr = self._scatter_mean(x_b, ei_CR[0], N)
            ctx_list.append((c_cr, r_cr)); ctx_names.append('CR')

        if len(ctx_list) == 0:
            return torch.zeros_like(x)

        path_c_outputs, path_r_outputs = [], []
        for name, (c_ctx, r_ctx) in zip(ctx_names, ctx_list):
            c_proj = self.path_projs[name](torch.cat([x[c_idx], c_ctx[c_idx]], dim=-1))
            r_proj = self.path_projs[name](torch.cat([x[r_idx], r_ctx[r_idx]], dim=-1))
            path_c_outputs.append(c_proj)
            path_r_outputs.append(r_proj)

        c_stack = torch.stack(path_c_outputs, dim=0)
        r_stack = torch.stack(path_r_outputs, dim=0)

        if c_stack.size(0) > 1:
            c_scores = torch.stack([self.path_attn['C'](h).squeeze(-1) for h in c_stack], dim=0)
            r_scores = torch.stack([self.path_attn['R'](h).squeeze(-1) for h in r_stack], dim=0)
            c_attn = F.softmax(c_scores, dim=0).unsqueeze(-1)
            r_attn = F.softmax(r_scores, dim=0).unsqueeze(-1)
            c_fused = (c_stack * c_attn).sum(0)
            r_fused = (r_stack * r_attn).sum(0)
        else:
            c_fused = c_stack.squeeze(0)
            r_fused = r_stack.squeeze(0)

        path_enhanced = torch.zeros(N, H, device=device)
        path_enhanced[c_off:c_off + c_cnt] = c_fused
        path_enhanced[r_off:r_off + r_cnt] = r_fused
        return self.out_proj(path_enhanced) + x


class GATLayer(nn.Module):
    def __init__(self, in_features, out_features, heads=4, dropout=0.3, concat=True):
        super().__init__()
        self.W = nn.Linear(in_features, heads * out_features, bias=False)
        self.a_src = nn.Parameter(torch.Tensor(1, heads, out_features))
        self.a_dst = nn.Parameter(torch.Tensor(1, heads, out_features))
        self.bias = nn.Parameter(torch.Tensor(heads * out_features) if concat else torch.Tensor(out_features))
        self.heads, self.out_features, self.concat = heads, out_features, concat
        self.reset_parameters()
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index):
        N = x.size(0)
        h = self.W(x).view(N, self.heads, self.out_features)
        src, dst = edge_index
        e = self.leaky_relu((h[src] * self.a_src).sum(-1) + (h[dst] * self.a_dst).sum(-1))

        NEG = -1e9
        max_per_dst = torch.full((N, self.heads), NEG, device=x.device, dtype=e.dtype)
        max_per_dst.scatter_reduce_(
            0, dst.unsqueeze(-1).expand(-1, self.heads), e,
            reduce='amax', include_self=True
        )
        max_per_dst = torch.where(max_per_dst <= NEG / 2,
                                  torch.zeros_like(max_per_dst), max_per_dst)

        alpha = torch.exp(e - max_per_dst[dst])
        sum_per_dst = torch.zeros(N, self.heads, device=x.device)
        sum_per_dst.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.heads), alpha)
        alpha = alpha / (sum_per_dst[dst] + 1e-9)
        alpha = self.dropout(alpha)

        out = torch.zeros(N, self.heads, self.out_features, device=x.device)
        out.index_add_(0, dst, h[src] * alpha.unsqueeze(-1))
        return (out.view(N, self.heads * self.out_features) if self.concat else out.mean(1)) + self.bias


class GlobalGATEncoder(nn.Module):
    def __init__(self, hidden_dim=64, num_heads=4, num_layers=2, dropout=0.3):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.layers = nn.ModuleList()
        self.layers.append(GATLayer(hidden_dim, hidden_dim // num_heads, num_heads, dropout, True))
        for _ in range(num_layers - 2):
            self.layers.append(GATLayer(hidden_dim, hidden_dim // num_heads, num_heads, dropout, True))
        if num_layers > 1:
            self.layers.append(GATLayer(hidden_dim, hidden_dim, 1, dropout, False))
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
            for _ in range(num_layers)
        ])
        self.res_projs = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) if i == num_layers - 1 and num_layers > 1 else nn.Identity()
            for i in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = x
        for i, layer in enumerate(self.layers):
            h_trans = layer(h, edge_index)
            if i < len(self.layers) - 1:
                h_trans = self.dropout(F.elu(h_trans))
            res = self.res_projs[i](h)
            gate = self.gates[i](torch.cat([h_trans, res], 1))
            h = gate * h_trans + (1 - gate) * res
        return self.norm(h)


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim, num_sources):
        super().__init__()
        self.gate = nn.Linear(hidden_dim * num_sources, num_sources)

    def forward(self, feats):
        N = feats[0].size(0)
        flat = torch.stack(feats, 1).reshape(N, -1)
        w = torch.softmax(self.gate(flat), dim=1)
        return (torch.stack(feats, 1) * w.unsqueeze(-1)).sum(1), w


class SimilarityProjection(nn.Module):
    def __init__(self, input_dims, output_dim=64):
        super().__init__()
        self.projs = nn.ModuleDict({k: nn.Linear(v, output_dim) for k, v in input_dims.items()})
        self.norms = nn.ModuleDict({k: nn.LayerNorm(output_dim) for k in input_dims})

    def forward(self, sim_dict):
        return {k: F.relu(self.norms[k](self.projs[k](v))) for k, v in sim_dict.items()}


class RawSimSummary(nn.Module):
    """从原始相似度矩阵每行提取定长统计摘要,作为与图传播解耦的 MI view_b"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(5, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, sim_dict):
        out = {}
        for k, S in sim_dict.items():
            x = S
            mean = x.mean(dim=1, keepdim=True)
            mx = x.max(dim=1, keepdim=True).values
            mn = x.min(dim=1, keepdim=True).values
            std = x.std(dim=1, keepdim=True, unbiased=False)
            med = x.median(dim=1, keepdim=True).values
            stats = torch.cat([mean, mx, mn, std, med], dim=1)
            out[k] = self.norm(self.proj(stats))
        return out


class RGATEncoder(nn.Module):
    RELS = ['C_M', 'C_D', 'C_R', 'M_D', 'M_R', 'D_R', 'M_G', 'D_G', 'G_R', 'G_G', 'R_R']

    def __init__(self, hidden_dim=64, num_heads=4, num_layers=1, dropout=0.3):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.rel_names = self.RELS
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(nn.ModuleDict({
                r: GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
                for r in self.rel_names
            }))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.rel_weights = nn.Parameter(torch.ones(len(self.rel_names)))
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_dict, ei_dict, offsets):
        device = next(self.parameters()).device
        N = sum(f.shape[0] for f in x_dict.values())
        x = torch.zeros(N, self.hidden_dim, device=device)
        for nt, f in x_dict.items():
            off = int(offsets[nt].item()) if isinstance(offsets[nt], torch.Tensor) else int(offsets[nt])
            x[off:off + f.shape[0]] = f

        for l in range(len(self.convs)):
            outs, used_idx = [], []
            for i, r in enumerate(self.rel_names):
                if r in ei_dict and ei_dict[r].shape[1] > 0:
                    outs.append(self.convs[l][r](x, ei_dict[r]))
                    used_idx.append(i)
            if outs:
                w = F.softmax(self.rel_weights[used_idx], dim=0)
                x = (torch.stack(outs, 0) * w.view(-1, 1, 1)).sum(0)
                x = F.dropout(F.relu(self.norms[l](x)), p=0.3, training=self.training)
        return self.out_norm(self.final_proj(x) + x)


class CRClassifier(nn.Module):
    """
    pair-level 交互特征:concat(c, r, c*r, |c-r|) -> 4*hidden_dim
    提升对 c-r 交互的建模能力
    """
    def __init__(self, hidden_dim, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, c, r):
        pair = torch.cat([c, r, c * r, torch.abs(c - r)], dim=1)
        return self.mlp(pair).squeeze(-1)


# ==================== 3. 核心模型 ====================
class HPM_GDN(nn.Module):
    def __init__(self, input_dims, hidden_dim=64, dropout=0.3, preprocessor=None,
                 ortho_mode='path_base', mi_temperature=0.5,
                 lambda_ortho=0.05, lambda_mi=0.2):
        super().__init__()
        self.preprocessor = preprocessor
        self.hidden_dim = hidden_dim

        self.sim_proj = SimilarityProjection(input_dims, hidden_dim)
        self.raw_summary = RawSimSummary(hidden_dim)
        self.rgat = RGATEncoder(hidden_dim, 4, 1, dropout)
        self.path_module = HeterogeneousPathAware(hidden_dim, num_rel_types=16)
        self.global_gat = GlobalGATEncoder(hidden_dim, 4, 2, dropout)

        num_sources = 3 if ABLATION['use_path'] else 2
        self.fusion = GatedFusion(hidden_dim, num_sources)
        self.classifier = CRClassifier(hidden_dim, dropout)

        self.mi_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.mi_view_b_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.lambda_ortho = lambda_ortho
        self.lambda_mi = lambda_mi
        self.temperature = mi_temperature
        self.ortho_mode = ortho_mode

        self.rel_id_map = {r: i for i, r in enumerate(RGATEncoder.RELS)}
        for r in RGATEncoder.RELS:
            self.rel_id_map[f"{r.split('_')[1]}_{r.split('_')[0]}"] = len(self.rel_id_map)

    def encode_nodes(self, sim_tensors, ei_dict, offsets, drop_edge_p=0.0):
        """
        训练时可对 ei_dict 做 DropEdge(随机删除边)
        drop_edge_p: 每条边被删除的概率
        """
        device = next(self.parameters()).device
        clean_off = {k: int(v.item()) if isinstance(v, torch.Tensor) else int(v)
                     for k, v in offsets.items()}

        # 【改】DropEdge
        if drop_edge_p > 0.0 and self.training:
            ei_used = {}
            for rel, ei in ei_dict.items():
                if ei.numel() == 0:
                    ei_used[rel] = ei
                    continue
                keep = torch.rand(ei.size(1), device=device) > drop_edge_p
                ei_used[rel] = ei[:, keep]
        else:
            ei_used = ei_dict

        x_dict = self.sim_proj(sim_tensors)
        rgat_emb = self.rgat(x_dict, ei_used, clean_off)

        merged_edges = torch.cat(
            [ei.to(device) for ei in ei_used.values() if ei.shape[1] > 0], dim=1
        )

        if ABLATION['use_path']:
            path_emb = self.path_module(
                rgat_emb, ei_used, self.preprocessor.node_type_offsets,
                self.preprocessor.node_counts, rel_ids=self.rel_id_map
            )
            fusion_inputs = [rgat_emb, path_emb]
        else:
            path_emb = None
            fusion_inputs = [rgat_emb]

        global_emb = self.global_gat(rgat_emb, merged_edges)
        fusion_inputs.append(global_emb)
        node_embs, fusion_w = self.fusion(fusion_inputs)

        raw_summary = self.raw_summary(sim_tensors)
        raw_feat = torch.cat([raw_summary[nt] for nt in self.preprocessor.NODE_ORDER], dim=0)
        mi_view_b = self.mi_view_b_proj(torch.cat([global_emb, raw_feat], dim=-1))

        return dict(
            node_embs=node_embs,
            rgat_emb=rgat_emb,
            path_emb=path_emb,
            global_emb=global_emb,
            mi_view_a=self.mi_proj(rgat_emb),
            mi_view_b=mi_view_b,
        )

    def pair_head(self, node_embs, c_idx, r_idx):
        return self.classifier(node_embs[c_idx], node_embs[r_idx])

    def aux_losses(self, cache, c_idx, r_idx, full_node_mask=None):
        device = c_idx.device
        batch_nodes = torch.unique(torch.cat([c_idx, r_idx], 0))
        B = batch_nodes.size(0)

        mi_a = F.normalize(cache['mi_view_a'][batch_nodes], dim=-1)
        mi_b = F.normalize(cache['mi_view_b'][batch_nodes], dim=-1)
        logits = (mi_a @ mi_b.T) / self.temperature
        labels = torch.arange(B, device=device)
        mi_loss = F.cross_entropy(logits, labels)

        def ortho(x, y, mask):
            xn = F.normalize(x[mask], dim=-1)
            yn = F.normalize(y[mask], dim=-1)
            return torch.mean((xn * yn).sum(-1) ** 2)

        if full_node_mask is not None and full_node_mask.numel() >= batch_nodes.numel():
            ortho_nodes = full_node_mask
        else:
            ortho_nodes = batch_nodes

        if cache['path_emb'] is None:
            ortho_loss = torch.tensor(0.0, device=device)
        else:
            p, b, g = cache['path_emb'], cache['rgat_emb'], cache['global_emb']
            if self.ortho_mode == 'triple':
                ortho_loss = ortho(p, b, ortho_nodes) + ortho(p, g, ortho_nodes) + \
                             0.5 * ortho(b, g, ortho_nodes)
            else:
                ortho_loss = ortho(p, b, ortho_nodes)
        return ortho_loss, mi_loss


# ==================== 4. 训练与评估====================
class KFoldTrainer:
    def __init__(self, preprocessor, device, config,
                 n_splits=5, epochs=1000, lr=1e-3, weight_decay=1e-4, patience=20,
                 batch_size=256, eval_every=10, tsne_fold_idx=0,
                 ortho_sample_size=2048, drop_edge_p=0.1,
                 val_ratio=0.15):
        self.preprocessor = preprocessor
        self.device = device
        self.config = config
        self.n_splits = n_splits
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.batch_size = batch_size
        self.eval_every = eval_every
        self.tsne_fold_idx = tsne_fold_idx
        self.ortho_sample_size = ortho_sample_size
        self.drop_edge_p = drop_edge_p
        self.val_ratio = val_ratio

        # 原有记录
        self.fold_results = []
        self.all_preds, self.all_labels = [], []
        self.all_c_ids, self.all_r_ids = [], []
        self.all_pair_embs = []
        self.tsne_records = {}
        self.fold_test_preds = []
        self.fold_test_labels = []

        # 新增记录：训练历史（用于画 Loss/LR 曲线）
        self.fold_loss_history = []        # list[list[float]]
        self.fold_lr_history = []          # list[list[float]]
        self.fold_va_auc_history = []      # list[list[float]] (可选，辅助观察)
        self.fold_fusion_weights = []      # list[np.ndarray] (每折最后一个 epoch 的平均融合权重)

        self.offsets = preprocessor.node_type_offsets
        self.c_off = self.offsets['C']
        self.r_off = self.offsets['R']
        self._ortho_full_nodes = None

    # ---------- 内部工具 ----------
    def _get_ortho_full_nodes(self, N):
        if self._ortho_full_nodes is None:
            if N <= self.ortho_sample_size:
                self._ortho_full_nodes = torch.arange(N, device=self.device)
            else:
                g = torch.Generator(device=self.device)
                g.manual_seed(42)
                self._ortho_full_nodes = torch.randperm(
                    N, generator=g, device=self.device)[:self.ortho_sample_size]
        return self._ortho_full_nodes

    def _to_global(self, pairs_local):
        c = torch.as_tensor(pairs_local[:, 0], dtype=torch.long, device=self.device) + self.c_off
        r = torch.as_tensor(pairs_local[:, 1], dtype=torch.long, device=self.device) + self.r_off
        return c, r

    # ---------- 主流程 ----------
    def run(self, sim_tensors, ei_dict, all_pos_cr, neg_ratio=1.0):
        self.fold_results.clear()
        self.all_preds.clear(); self.all_labels.clear()
        self.all_c_ids.clear(); self.all_r_ids.clear()
        self.all_pair_embs.clear()
        self.tsne_records.clear()
        self.fold_test_preds.clear(); self.fold_test_labels.clear()
        self.fold_loss_history.clear()
        self.fold_lr_history.clear()
        self.fold_va_auc_history.clear()
        self.fold_fusion_weights.clear()

        n_pos = len(all_pos_cr)
        n_neg = int(n_pos * neg_ratio)
        global_neg = self.preprocessor.build_global_negative_pool(n_neg, seed=2024)
        all_pairs = np.concatenate([all_pos_cr, global_neg], axis=0)      # 8168
        all_labels_full = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.float32)

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)

        for fold, (train_val_idx, te_idx) in enumerate(kf.split(all_pairs)):
            print(f"\n========== Fold {fold + 1}/{self.n_splits} ==========")

            tv_pairs, tv_labels = all_pairs[train_val_idx], all_labels_full[train_val_idx]
            te_pairs, te_labels = all_pairs[te_idx], all_labels_full[te_idx]

            # 内层分层切 15% 做 val
            tr_pairs, va_pairs, tr_labels, va_labels = train_test_split(
                tv_pairs, tv_labels,
                test_size=self.val_ratio,
                stratify=tv_labels,
                random_state=1000 + fold,
            )
            rng = np.random.RandomState(2000 + fold)
            perm = rng.permutation(len(tr_pairs))
            tr_pairs, tr_labels = tr_pairs[perm], tr_labels[perm]

            print(f"  Train: {len(tr_pairs)} (正{int(tr_labels.sum())}/负{len(tr_labels) - int(tr_labels.sum())}) "
                  f"| Valid: {len(va_pairs)} (正{int(va_labels.sum())}/负{len(va_labels) - int(va_labels.sum())}) "
                  f"| Test: {len(te_pairs)} (正{int(te_labels.sum())}/负{len(te_labels) - int(te_labels.sum())})")

            self.model = HPM_GDN(**self.config, preprocessor=self.preprocessor).to(self.device)

            best_val_metrics, _, best_va_embs, best_va_labels = self._train_fold(
                sim_tensors, ei_dict, tr_pairs, tr_labels, va_pairs, va_labels,
                fold_idx=fold,
            )

            # test 只评估一次
            te_c, te_r = self._to_global(te_pairs)
            test_metrics, test_preds, test_embs = self._evaluate_full(
                sim_tensors, ei_dict, te_c, te_r, te_labels
            )

            self.fold_results.append(test_metrics)
            self.fold_test_preds.append(test_preds)
            self.fold_test_labels.append(te_labels)
            self.all_preds.extend(test_preds)
            self.all_labels.extend(te_labels)
            self.all_c_ids.extend(te_c.cpu().numpy())
            self.all_r_ids.extend(te_r.cpu().numpy())
            self.all_pair_embs.append(test_embs)

            print(f"  Fold {fold + 1} [Val] AUC={best_val_metrics['AUC']:.4f} | "
                  f"[Test] AUC={test_metrics['AUC']:.4f}  AUPR={test_metrics['AUPR']:.4f}")

        aucs = [r['AUC'] for r in self.fold_results]
        auprs = [r['AUPR'] for r in self.fold_results]
        print(f"\n>>> HPM-GDN 最终 5 折 TEST: AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | "
              f"AUPR = {np.mean(auprs):.4f} ± {np.std(auprs):.4f}")

        # ========== 保存与可视化 ==========
        self._save_csv()
        self._plot_curves()               # ROC/PR 5 折
        self._plot_training_history()     
        self._plot_fold_metrics()         
        self._plot_confusion_matrix()     
        self._plot_score_distribution()   
        self._plot_fusion_weights()       

        all_oof_embs = np.concatenate(self.all_pair_embs, axis=0)
        all_oof_labels = np.array(self.all_labels)
        self._plot_tsne_full_oof(all_oof_embs, all_oof_labels)
        self._plot_tsne_epoch1_vs_best()

    # ---------- 单折训练 + 早停 ----------
    def _train_fold(self, sim_tensors, ei_dict, tr_pairs, tr_labels,
                    va_pairs, va_labels, fold_idx=0):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss().to(self.device)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5)

        tr_c, tr_r = self._to_global(tr_pairs)
        tr_y = torch.as_tensor(tr_labels, device=self.device)
        va_c, va_r = self._to_global(va_pairs)

        N_total = self.preprocessor.total_nodes
        ortho_full_nodes = self._get_ortho_full_nodes(N_total)

        best_auc, patience_cnt, best_metrics, best_state = 0.0, 0, None, None
        best_va_preds, best_va_embs, best_va_labels = None, None, None
        first_eval_done = False

        # 本地训练历史记录
        epoch_losses = []
        epoch_lrs = []
        epoch_va_aucs = []      # 每 eval_every 记录一次
        last_fusion_weights = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_start = time.time()
            perm = torch.randperm(len(tr_c), device=self.device)
            epoch_loss = 0.0

            for i in range(0, len(perm), self.batch_size):
                idx = perm[i:i + self.batch_size]
                bc, br, by = tr_c[idx], tr_r[idx], tr_y[idx]
                optimizer.zero_grad()

                cache = self.model.encode_nodes(
                    sim_tensors, ei_dict, self.offsets,
                    drop_edge_p=self.drop_edge_p,
                )
                logits = self.model.pair_head(cache['node_embs'], bc, br)
                bce = criterion(logits, by)

                ortho_loss = mi_loss = torch.tensor(0.0, device=self.device)
                if ABLATION['use_ortho'] or ABLATION['use_mi']:
                    o, m = self.model.aux_losses(cache, bc, br, full_node_mask=ortho_full_nodes)
                    if ABLATION['use_ortho']: ortho_loss = o
                    if ABLATION['use_mi']: mi_loss = m

                total = bce + self.model.lambda_ortho * ortho_loss + self.model.lambda_mi * mi_loss
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += bce.item() * len(idx)
                del cache, logits, bce, ortho_loss, mi_loss, total

            epoch_loss /= len(tr_c)
            epoch_time = time.time() - epoch_start

            # 记录每个 epoch 的 loss 与 lr
            epoch_losses.append(epoch_loss)
            epoch_lrs.append(optimizer.param_groups[0]['lr'])

            # 验证集评估 + 早停
            if (epoch + 1) % self.eval_every == 0:
                metrics, va_preds, va_embs = self._evaluate_full(
                    sim_tensors, ei_dict, va_c, va_r, va_labels
                )
                epoch_va_aucs.append(metrics['AUC'])

                # 记录融合权重（可选）
                if ABLATION.get('use_fusion', True):
                    with torch.no_grad():
                        self.model.eval()
                        cache_eval = self.model.encode_nodes(
                            sim_tensors, ei_dict, self.offsets, drop_edge_p=0.0)
                        fusion_sources = [cache_eval['rgat_emb']]
                        if cache_eval['path_emb'] is not None:
                            fusion_sources.append(cache_eval['path_emb'])
                        if cache_eval['global_emb'] is not None:
                            fusion_sources.append(cache_eval['global_emb'])
                        if len(fusion_sources) > 1:
                            _, w = self.model.fusion(fusion_sources)
                            last_fusion_weights = w.mean(0).detach().cpu().numpy()

                # t-SNE 首个评估点
                if fold_idx == self.tsne_fold_idx and not first_eval_done:
                    key = f"fold{fold_idx + 1}_epoch1"
                    self.tsne_records[key] = dict(
                        emb=va_embs.copy(), lbl=va_labels.copy(),
                        auc=metrics['AUC'], epoch=epoch + 1,
                    )
                    first_eval_done = True

                scheduler.step(metrics['AUC'])
                improved = metrics['AUC'] > best_auc
                if improved:
                    best_auc = metrics['AUC']
                    best_metrics = metrics
                    best_state = copy.deepcopy(self.model.state_dict())
                    best_va_preds = va_preds
                    best_va_embs = va_embs.copy()
                    best_va_labels = va_labels.copy()
                    patience_cnt = 0
                else:
                    patience_cnt += 1

                if (epoch + 1) % 5 == 0 or improved:
                    print(f"  [Ep {epoch + 1:>3}] loss={epoch_loss:.4f} "
                          f"VA AUC={metrics['AUC']:.4f} AUPR={metrics['AUPR']:.4f} "
                          f"pat={patience_cnt}/{self.patience} t={epoch_time:.1f}s")

                if patience_cnt >= self.patience:
                    print(f"  Early stop @ epoch {epoch + 1}")
                    break

        # 恢复验证集最优权重
        if best_state is not None:
            self.model.load_state_dict(best_state)

        # 追加到全局历史
        self.fold_loss_history.append(epoch_losses)
        self.fold_lr_history.append(epoch_lrs)
        self.fold_va_auc_history.append(epoch_va_aucs)
        if last_fusion_weights is not None:
            self.fold_fusion_weights.append(last_fusion_weights)

        # t-SNE 最优评估点
        if fold_idx == self.tsne_fold_idx and best_va_embs is not None:
            key = f"fold{fold_idx + 1}_best"
            self.tsne_records[key] = dict(
                emb=best_va_embs.copy(), lbl=best_va_labels.copy(),
                auc=best_metrics['AUC'], epoch='best',
            )

        return best_metrics, best_va_preds, best_va_embs, best_va_labels

    # ---------- 评估 ----------
    @torch.no_grad()
    def _evaluate_raw(self, sim, ei, c_idx, r_idx):
        self.model.eval()
        cache = self.model.encode_nodes(sim, ei, self.offsets, drop_edge_p=0.0)
        node_embs = cache['node_embs']
        all_probs = []
        for i in range(0, len(c_idx), 512):
            bc, br = c_idx[i:i + 512], r_idx[i:i + 512]
            logits = self.model.pair_head(node_embs, bc, br)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
        p = np.concatenate(all_probs)
        pair_feat = torch.cat([node_embs[c_idx], node_embs[r_idx]], dim=-1).cpu().numpy()
        return p, pair_feat

    def _evaluate_full(self, sim, ei, c_idx, r_idx, y_np):
        p, embs = self._evaluate_raw(sim, ei, c_idx, r_idx)
        y = y_np.astype(int)
        preds_bin = (p >= 0.5).astype(int)
        metrics = {
            'AUC': roc_auc_score(y, p),
            'AUPR': average_precision_score(y, p),
            'Accuracy': accuracy_score(y, preds_bin),
            'F1-Score': f1_score(y, preds_bin, zero_division=0),
            'Precision': precision_score(y, preds_bin, zero_division=0),
            'Recall': recall_score(y, preds_bin, zero_division=0),
        }
        return metrics, p, embs

    def _save_csv(self):
        df = pd.DataFrame({
            'circRNA_id': [f"C_{c - self.c_off}" for c in self.all_c_ids],
            'drug_id': [f"R_{r - self.r_off}" for r in self.all_r_ids],
            'true_label': self.all_labels,
            'prediction': self.all_preds,
        })
        df.to_csv('HPM_GDN_predictions.csv', index=False)
        print(f"✅ 已保存 OOF 预测结果至 HPM_GDN_predictions.csv ({len(df)} 行)")

    # ---------- 绘图：ROC/PR ----------
    def _plot_curves(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        
        # 定义公共的网格点用于插值计算 mean ± std
        grid = np.linspace(0.0, 1.0, 100)

        # ==================== 1. ROC 曲线 ====================
        ax_roc = axes[0]
        tprs, aucs = [], []

        for i in range(self.n_splits):
            y_fold = np.array(self.fold_test_labels[i]).astype(int)
            p_fold = np.array(self.fold_test_preds[i])
            fpr, tpr, _ = roc_curve(y_fold, p_fold)
            auc_val = roc_auc_score(y_fold, p_fold)
            aucs.append(auc_val)
            
            # 画单折曲线
            ax_roc.plot(fpr, tpr, color=colors[i], lw=1.2, alpha=0.4,
                        label=f'Fold {i+1} (AUC = {auc_val:.4f})')
            
            # 插值到公共网格，注意去重防止 np.interp 报错
            unique_fpr, unique_indices = np.unique(fpr, return_index=True)
            unique_tpr = tpr[unique_indices]
            interp_tpr = np.interp(grid, unique_fpr, unique_tpr)
            interp_tpr[0] = 0.0  # 强制起点
            tprs.append(interp_tpr)

        # 计算均值与标准差
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0)
        mean_tpr[-1] = 1.0   # 强制终点
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)

        # 画 Mean ± Std 曲线和阴影
        ax_roc.plot(grid, mean_tpr, color='black', lw=2.5, linestyle='--',
                    label=f'Mean ROC (AUC = {mean_auc:.4f} ± {std_auc:.4f})')
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        ax_roc.fill_between(grid, tprs_lower, tprs_upper, color='grey', alpha=0.3,
                            label='± 1 std. dev.')

        ax_roc.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':')
        ax_roc.set_xlabel('False Positive Rate', fontsize=12)
        ax_roc.set_ylabel('True Positive Rate', fontsize=12)
        ax_roc.set_title('ROC Curves (5-Fold Test Sets)', fontsize=14)
        ax_roc.legend(loc='lower right', fontsize=10)
        ax_roc.grid(alpha=0.3)

        # ==================== 2. PR 曲线 ====================
        ax_pr = axes[1]
        precisions, aps = [], []

        for i in range(self.n_splits):
            y_fold = np.array(self.fold_test_labels[i]).astype(int)
            p_fold = np.array(self.fold_test_preds[i])
            prec, rec, _ = precision_recall_curve(y_fold, p_fold)
            ap_val = average_precision_score(y_fold, p_fold)
            aps.append(ap_val)
            
            # 画单折曲线
            ax_pr.plot(rec, prec, color=colors[i], lw=1.2, alpha=0.4,
                       label=f'Fold {i+1} (AUPR = {ap_val:.4f})')
            
            # 插值到公共网格 (注意 rec 是降序的，插值前需要反转)
            rec = rec[::-1]
            prec = prec[::-1]
            unique_rec, unique_indices = np.unique(rec, return_index=True)
            unique_prec = prec[unique_indices]
            interp_prec = np.interp(grid, unique_rec, unique_prec)
            precisions.append(interp_prec)

        # 计算均值与标准差
        mean_prec = np.mean(precisions, axis=0)
        std_prec = np.std(precisions, axis=0)
        mean_ap = np.mean(aps)
        std_ap = np.std(aps)

        # 画 Mean ± Std 曲线和阴影
        ax_pr.plot(grid, mean_prec, color='black', lw=2.5, linestyle='--',
                   label=f'Mean PR (AUPR = {mean_ap:.4f} ± {std_ap:.4f})')
        prec_upper = np.minimum(mean_prec + std_prec, 1)
        prec_lower = np.maximum(mean_prec - std_prec, 0)
        ax_pr.fill_between(grid, prec_lower, prec_upper, color='grey', alpha=0.3,
                           label='± 1 std. dev.')

        ax_pr.set_xlabel('Recall', fontsize=12)
        ax_pr.set_ylabel('Precision', fontsize=12)
        ax_pr.set_title('PR Curves (5-Fold Test Sets)', fontsize=14)
        ax_pr.legend(loc='lower left', fontsize=10)
        ax_pr.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('HPM_GDN_ROC_PR_TestFolds.png', dpi=300)
        plt.close()
        print("✅ 已保存 5 折 Test 集的 ROC/PR 拼图至: HPM_GDN_ROC_PR_TestFolds.png")

    # ---------- 绘图 1：Loss / LR 曲线 ----------
    def _plot_training_history(self):
        if not self.fold_loss_history:
            return
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = plt.cm.tab10(np.linspace(0, 1, 10))

        ax = axes[0]
        for i, losses in enumerate(self.fold_loss_history):
            ax.plot(losses, color=colors[i], alpha=0.8, label=f'Fold {i+1}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training Loss (BCE)')
        ax.set_title('Training Loss per Fold')
        ax.legend()
        ax.grid(alpha=0.3)

        ax = axes[1]
        for i, lrs in enumerate(self.fold_lr_history):
            ax.plot(lrs, color=colors[i], alpha=0.8, label=f'Fold {i+1}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule per Fold')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('HPM_GDN_training_history.png', dpi=300)
        plt.close()
        print("✅ 已保存 Loss/LR 曲线至: HPM_GDN_training_history.png")

    # ---------- 绘图 2：每折指标对比 ----------
    def _plot_fold_metrics(self):
        metrics_names = ['AUC', 'AUPR', 'F1-Score', 'Accuracy']
        folds = [f'Fold {i+1}' for i in range(self.n_splits)]
        x = np.arange(len(folds))
        width = 0.15

        fig, ax = plt.subplots(figsize=(10, 5))
        for j, metric in enumerate(metrics_names):
            vals = [r[metric] for r in self.fold_results]
            ax.bar(x + j*width, vals, width, label=metric)

        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(folds)
        ax.set_ylabel('Score')
        ax.set_title('Metrics Across 5 Folds')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('HPM_GDN_Fold_Metrics.png', dpi=300)
        plt.close()
        print("✅ 已保存每折指标对比柱状图: HPM_GDN_Fold_Metrics.png")

    # ---------- 绘图 3：混淆矩阵 (不依赖 seaborn) ----------
    def _plot_confusion_matrix(self):
        from sklearn.metrics import confusion_matrix
        y_all = np.array(self.all_labels).astype(int)
        p_all = np.array(self.all_preds)
        preds_bin = (p_all >= 0.5).astype(int)
        cm = confusion_matrix(y_all, preds_bin)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred Neg', 'Pred Pos'])
        ax.set_yticklabels(['True Neg', 'True Pos'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title('Confusion Matrix (All OOF Test Predictions)')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]),
                        ha='center', va='center',
                        color='white' if cm[i, j] > cm.max()/2 else 'black')
        plt.tight_layout()
        plt.savefig('HPM_GDN_ConfusionMatrix.png', dpi=300)
        plt.close()
        print("✅ 已保存混淆矩阵: HPM_GDN_ConfusionMatrix.png")

    # ---------- 绘图 4：预测分数分布 ----------
    def _plot_score_distribution(self):
        y_all = np.array(self.all_labels).astype(int)
        p_all = np.array(self.all_preds)

        plt.figure(figsize=(8, 5))
        plt.hist(p_all[y_all == 0], bins=50, alpha=0.6, label='True Negative',
                 color='blue', density=True)
        plt.hist(p_all[y_all == 1], bins=50, alpha=0.6, label='True Positive',
                 color='red', density=True)
        plt.xlabel('Predicted Probability')
        plt.ylabel('Density')
        plt.title('Score Distribution (OOF Test Predictions)')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('HPM_GDN_Score_Distribution.png', dpi=300)
        plt.close()
        print("✅ 已保存预测分数分布: HPM_GDN_Score_Distribution.png")

    # ---------- 绘图 5：融合权重 ----------
    def _plot_fusion_weights(self):
        if not self.fold_fusion_weights:
            return
        weights = np.stack(self.fold_fusion_weights, axis=0)  # (fold, num_sources)
        labels = ['RGAT', 'Path', 'Global'][:weights.shape[1]]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(self.n_splits)
        bottom = np.zeros(self.n_splits)
        for i in range(weights.shape[1]):
            ax.bar(x, weights[:, i], bottom=bottom, label=labels[i])
            bottom += weights[:, i]

        ax.set_xticks(x)
        ax.set_xticklabels([f'Fold {i+1}' for i in range(self.n_splits)])
        ax.set_ylabel('Mean Fusion Weight (last eval)')
        ax.set_title('Gated Fusion Weights per Fold')
        ax.legend()
        plt.tight_layout()
        plt.savefig('HPM_GDN_Fusion_Weights.png', dpi=300)
        plt.close()
        print("✅ 已保存融合权重分布: HPM_GDN_Fusion_Weights.png")

    # ---------- 原有 t-SNE ----------
    def _tsne_2d(self, embeddings, perplexity_cap=30, random_state=42):
        n = len(embeddings)
        max_pts = 4000
        if n > max_pts:
            rng = np.random.RandomState(random_state)
            idx = rng.choice(n, max_pts, replace=False)
            embeddings = embeddings[idx]
        else:
            idx = None
        perplexity = min(perplexity_cap, max(5, len(embeddings) // 50))
        tsne = TSNE(n_components=2, random_state=random_state, init='pca',
                    learning_rate='auto', perplexity=perplexity)
        emb_2d = tsne.fit_transform(embeddings)
        return emb_2d, idx

    def _plot_tsne_full_oof(self, embeddings, labels):
        if embeddings is None or len(embeddings) < 10:
            return
        emb_2d, idx = self._tsne_2d(embeddings)
        lbl = labels[idx] if idx is not None else labels
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=lbl,
                              cmap='coolwarm', alpha=0.6, s=10)
        plt.colorbar(scatter, ticks=[0, 1], label='True Label')
        plt.title('t-SNE of All OOF C-R Pair Embeddings (HPM-GDN)')
        plt.tight_layout(); plt.savefig('HPM_GDN_tSNE_fullOOF.png', dpi=300); plt.close()
        print("✅ 已保存全 OOF (Test) t-SNE: HPM_GDN_tSNE_fullOOF.png")

    def _plot_tsne_epoch1_vs_best(self):
        fid = self.tsne_fold_idx + 1
        key1 = f"fold{fid}_epoch1"
        keyb = f"fold{fid}_best"
        if key1 not in self.tsne_records or keyb not in self.tsne_records:
            return

        rec1 = self.tsne_records[key1]
        recb = self.tsne_records[keyb]

        n = len(rec1['emb'])
        max_pts = 4000
        if n > max_pts:
            rng = np.random.RandomState(42)
            joint_idx = rng.choice(n, max_pts, replace=False)
        else:
            joint_idx = np.arange(n)

        emb1 = rec1['emb'][joint_idx]
        embb = recb['emb'][joint_idx]
        lbl = rec1['lbl'][joint_idx]

        emb1_2d = TSNE(n_components=2, random_state=42, init='pca',
                       learning_rate='auto',
                       perplexity=min(30, max(5, len(emb1) // 50))).fit_transform(emb1)
        embb_2d = TSNE(n_components=2, random_state=42, init='pca',
                       learning_rate='auto',
                       perplexity=min(30, max(5, len(embb) // 50))).fit_transform(embb)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        ax = axes[0]
        sc = ax.scatter(emb1_2d[:, 0], emb1_2d[:, 1], c=lbl,
                        cmap='coolwarm', alpha=0.6, s=10)
        ax.set_title(f'Fold {fid} — Epoch {rec1["epoch"]} (Val AUC={rec1["auc"]:.4f})')
        ax.set_xlabel('t-SNE dim 1'); ax.set_ylabel('t-SNE dim 2')
        plt.colorbar(sc, ax=ax, ticks=[0, 1], label='Label')

        ax = axes[1]
        sc = ax.scatter(embb_2d[:, 0], embb_2d[:, 1], c=lbl,
                        cmap='coolwarm', alpha=0.6, s=10)
        ax.set_title(f'Fold {fid} — Early Stop Best (Val AUC={recb["auc"]:.4f})')
        ax.set_xlabel('t-SNE dim 1'); ax.set_ylabel('t-SNE dim 2')
        plt.colorbar(sc, ax=ax, ticks=[0, 1], label='Label')

        plt.tight_layout()
        out = f'HPM_GDN_tSNE_Fold{fid}_epoch1_vs_best.png'
        plt.savefig(out, dpi=300); plt.close()
        print(f"✅ 已保存 epoch1 vs best 对比 t-SNE: {out}")

# ==================== 5. main====================
if __name__ == "__main__":
    set_seed(42)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    edge_data, similarity_matrices = load_data()
    preprocessor = DataPreprocessor(edge_data, similarity_matrices)
    sim_tensors, ei_dict, all_pos_cr = preprocessor.prepare_graph_data(device)
    print(f"  总节点数: {preprocessor.total_nodes}")
    print(f"  输入维度: {preprocessor.input_dims}")

    config = dict(
        input_dims=preprocessor.input_dims,
        hidden_dim=64,
        dropout=0.3,
        ortho_mode='path_base',
        mi_temperature=0.5,
        lambda_ortho=0.05,
        lambda_mi=0.05,
    )

    print("\n>>> HPM-GDN v2.8: 带 val 早停 + pair交互 + DropEdge + 随机负采样 <<<")
    trainer = KFoldTrainer(
        preprocessor, device, config,
        n_splits=5,
        epochs=1000,          # 上限,由早停提前终止
        lr=1e-3, weight_decay=1e-4,
        patience=20,
        batch_size=256, eval_every=10,
        ortho_sample_size=2048,   # ≥1477,覆盖全图
        drop_edge_p=0.1,
        val_ratio=0.15,           
    )
    trainer.run(sim_tensors, ei_dict, all_pos_cr, neg_ratio=1.0)