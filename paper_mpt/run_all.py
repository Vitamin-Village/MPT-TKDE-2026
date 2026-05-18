"""
Canonical paper MPT implementation.

This runner contains the model architecture and experiment loop used for the
paper's MPT experiments.
"""

import os, sys, math, random, warnings, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
from sklearn.datasets import load_wine, load_iris, load_diabetes, load_breast_cancer, fetch_california_housing
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from scipy.stats import skew

try:
    import xgboost as xgb; XGB = True
except: XGB = False
try:
    import lightgbm as lgb; LGB = True
except: LGB = False
try:
    import catboost as cb; CB = True
except: CB = False

warnings.filterwarnings('ignore')

# ============================================================================
# Loss Functions
# ============================================================================

def rbf_kernel(X, sigma=None):
    """RBF kernel with median heuristic for bandwidth."""
    XX = torch.mm(X, X.t())
    diag_X = torch.diag(XX).unsqueeze(1)
    dxx = diag_X + diag_X.t() - 2 * XX
    if sigma is None:
        # Median heuristic for data-adaptive bandwidth.
        positive_dists = dxx[dxx > 0]
        if positive_dists.numel() > 0:
            sigma = torch.sqrt(torch.median(positive_dists).detach() / 2.0).clamp(min=1e-5)
        else:
            sigma = torch.tensor(1.0, device=X.device)
    return torch.exp(-dxx / (2.0 * sigma**2))

def compute_hsic(Kx, Ky, m, H):
    """HSIC with pre-computed centering matrix."""
    if m < 2: return torch.tensor(0.0, device=Kx.device)
    return torch.trace(torch.mm(torch.mm(Kx, H), torch.mm(Ky, H))) / ((m - 1) ** 2)

def diversity_loss(group_representations):
    num_groups = len(group_representations)
    if num_groups < 2: return torch.tensor(0.0, device=group_representations[0].device)
    m = group_representations[0].size(0)
    device = group_representations[0].device
    H = torch.eye(m, device=device) - 1.0 / m
    kernels = [rbf_kernel(rep) for rep in group_representations]
    total_hsic = torch.tensor(0.0, device=device)
    count = 0
    for i in range(num_groups):
        for j in range(i + 1, num_groups):
            total_hsic += compute_hsic(kernels[i], kernels[j], m, H)
            count += 1
    return total_hsic / count if count > 0 else torch.tensor(0.0, device=device)

class MultiPerspectiveLoss(nn.Module):
    """MPT training loss with the paper weights."""
    def __init__(self, aux_weight=0.3, recon_weight=0.2, div_weight=0.1):
        super().__init__()
        self.aux_w = aux_weight
        self.recon_w = recon_weight
        self.div_w = div_weight

    def forward(self, outputs, targets, task_type):
        if task_type == 'classification':
            main_loss = F.cross_entropy(outputs['final_predictions'], targets.long())
            aux_loss = F.cross_entropy(outputs['aux_predictions'], targets.long())
        else:
            main_loss = F.mse_loss(outputs['final_predictions'].squeeze(), targets.float())
            aux_loss = F.mse_loss(outputs['aux_predictions'].squeeze(), targets.float())

        rp, rt = outputs['reconstruction_predictions'], outputs['reconstruction_targets']
        recon_loss = F.mse_loss(rp, rt) if rp is not None and rp.numel() > 0 else torch.tensor(0.0, device=main_loss.device)
        div_loss = diversity_loss(outputs['refined_groups'])

        total = main_loss + self.aux_w * aux_loss + self.recon_w * recon_loss + self.div_w * div_loss
        return total, {'total': total.item(), 'main': main_loss.item(),
                       'aux': aux_loss.item(), 'recon': recon_loss.item(), 'div': div_loss.item()}

# ============================================================================
# Model
# ============================================================================

class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, embed_dim):
        super().__init__()
        self.n_features, self.embed_dim = n_features, embed_dim
        self.value_embedding = nn.Sequential(
            nn.Linear(1, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(0.1))
        self.feature_embeddings = nn.Parameter(torch.randn(1, n_features, embed_dim) * 0.02)

    def forward(self, x):
        B = x.shape[0]
        x_flat = x.reshape(B * self.n_features, 1)
        embeds = self.value_embedding(x_flat).view(B, self.n_features, self.embed_dim)
        return embeds + self.feature_embeddings

class GlobalMaskedReconstruction(nn.Module):
    def __init__(self, n_features, embed_dim, n_classes, task_type, mask_prob=0.15):
        super().__init__()
        self.n_features, self.embed_dim, self.mask_prob = n_features, embed_dim, mask_prob
        self.feature_tokenizer = FeatureTokenizer(n_features, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.position_embeddings = nn.Parameter(torch.randn(1, n_features + 1, embed_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
        self.global_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.reconstruction_head = nn.Linear(embed_dim, 1)
        self.aux_prediction_head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, n_classes if task_type == 'classification' else 1))

    def forward(self, x, training=True):
        B, device = x.size(0), x.device
        feature_tokens = self.feature_tokenizer(x)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, feature_tokens], dim=1) + self.position_embeddings
        recon_preds, recon_targets, mask = None, None, None

        if training:
            mask = torch.rand(B, self.n_features, device=device) < self.mask_prob
            if mask.any():
                recon_targets = x[mask]
                # Apply the mask without chained indexing.
                mask_expanded = mask.unsqueeze(-1).expand_as(tokens[:, 1:, :])
                mask_token_exp = self.mask_token.expand_as(tokens[:, 1:, :])
                tokens = torch.cat([
                    tokens[:, :1, :],
                    torch.where(mask_expanded, mask_token_exp, tokens[:, 1:, :])
                ], dim=1)

        out = self.global_transformer(tokens)
        if training and mask is not None and recon_targets is not None and recon_targets.nelement() > 0:
            recon_preds = self.reconstruction_head(out[:, 1:, :][mask]).squeeze(-1)
        aux_preds = self.aux_prediction_head(out[:, 0, :])
        return {"learned_representations": out[:, 1:, :],
                "reconstruction_predictions": recon_preds,
                "reconstruction_targets": recon_targets,
                "aux_predictions": aux_preds}

class PerspectiveSpecificTransformer(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4,
            dim_feedforward=embed_dim, dropout=0.1, activation='gelu',
            batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
    def forward(self, x): return self.transformer(x)

class MultiPerspectiveProcessor(nn.Module):
    def __init__(self, n_features, max_groups, embed_dim):
        super().__init__()
        self.max_groups = max_groups
        self.group_cls_tokens = nn.Parameter(torch.randn(max_groups, embed_dim) * 0.02)
        self.group_transformers = nn.ModuleList([
            PerspectiveSpecificTransformer(embed_dim) for _ in range(max_groups)])
        self.group_position_embeddings = nn.Parameter(
            torch.randn(1, n_features + 1, embed_dim) * 0.02)

    def forward(self, learned_repr):
        B = learned_repr.size(0)
        ctx_vectors, spec_outputs = [], []
        for g in range(self.max_groups):
            cls = self.group_cls_tokens[g].unsqueeze(0).expand(B, 1, -1)
            inp = torch.cat([cls, learned_repr], dim=1) + self.group_position_embeddings
            out = self.group_transformers[g](inp)
            ctx_vectors.append(out.mean(dim=1))
            spec_outputs.append({'variable_interpretations': out[:, 1:, :]})
        return ctx_vectors, spec_outputs

class InterGroupInteraction(nn.Module):
    def __init__(self, embed_dim, max_groups):
        super().__init__()
        self.max_groups = max_groups
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.ffns = nn.ModuleList([nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim)) for _ in range(max_groups)])

    def forward(self, group_reps):
        seq = torch.stack(group_reps, dim=1)
        out, _ = self.attention(seq, seq, seq)
        enhanced = self.layer_norm(seq + out)
        return [self.ffns[g](enhanced[:, g, :]) for g in range(self.max_groups)]

class PerspectiveVariableGenerator(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.generator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim // 2), nn.GELU(), nn.Linear(embed_dim // 2, 1))

    def forward(self, refined, var_interp):
        attn_out, _ = self.attn(refined.unsqueeze(1), var_interp, var_interp)
        combined = torch.cat([attn_out.squeeze(1), refined], dim=-1)
        return self.generator(combined)

class VariableGenerationModule(nn.Module):
    def __init__(self, max_groups, embed_dim):
        super().__init__()
        self.generators = nn.ModuleList([
            PerspectiveVariableGenerator(embed_dim) for _ in range(max_groups)])

    def forward(self, refined, spec_outputs):
        return [self.generators[i](r, s['variable_interpretations'])
                for i, (r, s) in enumerate(zip(refined, spec_outputs))]

class AdaptiveGumbelSoftmax(nn.Module):
    def __init__(self, init_temp=1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.log(torch.tensor(init_temp)))
    def forward(self, logits, hard=False):
        return F.gumbel_softmax(logits, tau=torch.exp(self.log_temp), hard=hard)

class ContextualGatingNetwork(nn.Module):
    def __init__(self, embed_dim, max_groups, k_samples=5):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4,
                dim_feedforward=embed_dim, dropout=0.1, activation='gelu',
                batch_first=True, norm_first=True), num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim, 1))
        self.gumbel = AdaptiveGumbelSoftmax()
        self.k_samples = k_samples

    def forward(self, group_reps, training=True):
        seq = torch.stack(group_reps, dim=1)
        out = self.encoder(seq)
        logits = self.head(out).squeeze(-1)
        if training and self.k_samples > 1:
            samples = [self.gumbel(logits, hard=False) for _ in range(self.k_samples)]
            return torch.stack(samples).mean(dim=0)
        else:
            return self.gumbel(logits, hard=not training)

class MPT(nn.Module):
    """Canonical paper MPT architecture."""
    def __init__(self, n_features, n_classes, task_type, max_groups=4, embed_dim=64):
        super().__init__()
        self.task_type = task_type
        self.max_groups = max_groups
        self.global_reconstruction = GlobalMaskedReconstruction(
            n_features, embed_dim, n_classes, task_type)
        self.multi_perspective = MultiPerspectiveProcessor(n_features, max_groups, embed_dim)
        self.inter_group = InterGroupInteraction(embed_dim, max_groups)
        self.variable_gen = VariableGenerationModule(max_groups, embed_dim)
        self.gating = ContextualGatingNetwork(embed_dim, max_groups, k_samples=5)
        self.bn = nn.BatchNorm1d(max_groups)
        self.prediction_head = nn.Sequential(
            nn.Linear(max_groups, max_groups * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(max_groups * 2, max_groups * 2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(max_groups * 2, n_classes if task_type == 'classification' else 1))

    def forward(self, x, training=True):
        p1 = self.global_reconstruction(x, training=training)
        ctx, spec = self.multi_perspective(p1["learned_representations"])
        refined = self.inter_group(ctx)
        new_vars = torch.cat(self.variable_gen(refined, spec), dim=1)
        new_vars = self.bn(new_vars)
        # Gate the generated variables using inter-group representations.
        mask = self.gating(refined, training=training)
        gated = new_vars * mask
        preds = self.prediction_head(gated)

        out = {"final_predictions": preds, "new_features": gated, "selection_mask": mask}
        if training:
            out.update({"aux_predictions": p1["aux_predictions"],
                        "reconstruction_predictions": p1["reconstruction_predictions"],
                        "reconstruction_targets": p1["reconstruction_targets"],
                        "refined_groups": refined})
        return out

    def generate_features(self, data_np, batch_size, device):
        self.eval()
        n = len(data_np)
        G = self.max_groups
        all_feats = np.empty((n, G), dtype=np.float32)
        all_masks = np.empty((n, G), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, n, batch_size):
                end = min(i + batch_size, n)
                batch = torch.from_numpy(data_np[i:end]).float().to(device)
                out = self(batch, training=False)
                all_feats[i:end] = out['new_features'].cpu().numpy()
                all_masks[i:end] = out['selection_mask'].cpu().numpy()
        return all_feats, all_masks

# ============================================================================
# Data & Evaluation (same as original)
# ============================================================================

FIXED_SEEDS = {
    'wine': [229, 36, 8883, 4168, 5151],
    'iris': [7879, 9750, 3963, 4987, 1098],
    'breast_cancer': [5703, 8162, 6102, 9916, 5540],
    'german_credit': [6542, 3770, 5855, 4547, 5192],
    'churn': [1977, 2443, 8930, 3015, 9779],
    'adult': [9779, 3015, 8930, 2443, 1977],
    'credit_default': [9009, 3956, 8860, 4818, 4175],
    'diabetes': [2553, 7160, 1311, 5664, 2338],
    'insurance': [7543, 1638, 3758, 4304, 1320],
    'abalone': [9956, 9066, 2598, 9792, 2293],
    'california_housing': [6523, 3652, 9542, 4677, 3946],
}

class SimpleDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets)
    def __len__(self): return len(self.features)
    def __getitem__(self, idx): return self.features[idx], self.targets[idx]

def preprocess(features_df, target_series, task_type, cat_threshold=20):
    fc = features_df.copy()
    num_cols = [c for c in fc.columns if fc[c].dtype != 'object' and fc[c].dtype.name != 'category' and fc[c].nunique() > cat_threshold]
    cat_cols = [c for c in fc.columns if c not in num_cols]

    parts = []
    if cat_cols:
        for c in cat_cols:
            parts.append(LabelEncoder().fit_transform(fc[c].astype(str)).reshape(-1, 1))
    if num_cols:
        transformed = []
        for c in num_cols:
            col_data = fc[[c]].dropna()
            if len(col_data) > 20 and abs(skew(col_data.values.flatten())) > 1.0:
                try: transformed.append(PowerTransformer(method='yeo-johnson').fit_transform(col_data))
                except: transformed.append(col_data.values)
            else: transformed.append(col_data.values)
        parts.insert(0, StandardScaler().fit_transform(np.hstack(transformed)))

    X = np.hstack(parts) if parts else np.empty((len(features_df), 0))
    ts = None
    if task_type == 'regression':
        ts = StandardScaler()
        y = ts.fit_transform(target_series.values.reshape(-1, 1)).flatten()
    else:
        y = LabelEncoder().fit_transform(target_series.astype(str))
    return X, y, ts

def get_models(task_type, seed, only_models=None):
    from sklearn.linear_model import Ridge, Lasso
    if task_type == 'classification':
        m = {'LR': LogisticRegression(max_iter=1000, random_state=seed),
             'Ridge': LogisticRegression(max_iter=1000, penalty='l2', C=1.0, random_state=seed),
             'Lasso': LogisticRegression(max_iter=1000, penalty='l1', solver='saga', C=1.0, random_state=seed),
             'DT': DecisionTreeClassifier(random_state=seed),
             'RF': RandomForestClassifier(random_state=seed)}
        if XGB: m['XGB'] = xgb.XGBClassifier(random_state=seed, use_label_encoder=False, eval_metric='logloss', verbosity=0)
        if LGB: m['LGB'] = lgb.LGBMClassifier(random_state=seed, verbosity=-1)
        if CB: m['CB'] = cb.CatBoostClassifier(random_state=seed, verbose=0)
    else:
        m = {'LR': LinearRegression(),
             'Ridge': Ridge(alpha=1.0, random_state=seed),
             'Lasso': Lasso(alpha=0.01, max_iter=5000, random_state=seed),
             'DT': DecisionTreeRegressor(random_state=seed),
             'RF': RandomForestRegressor(random_state=seed)}
        if XGB: m['XGB'] = xgb.XGBRegressor(random_state=seed, verbosity=0)
        if LGB: m['LGB'] = lgb.LGBMRegressor(random_state=seed, verbosity=-1)
        if CB: m['CB'] = cb.CatBoostRegressor(random_state=seed, verbose=0)
    if only_models:
        m = {k: v for k, v in m.items() if k in only_models}
    return m

def evaluate(X_tr, y_tr, X_te, y_te, nf_tr, nf_te, task_type, seed, ts=None):
    sets = {"Original": (X_tr, X_te), "Generated": (nf_tr, nf_te),
            "Combined": (np.hstack([X_tr, nf_tr]), np.hstack([X_te, nf_te]))}
    metric = "Accuracy" if task_type == 'classification' else "R2"
    rows = []
    for fs, (xtr, xte) in sets.items():
        if xtr.shape[1] == 0: continue
        for mn, model in get_models(task_type, seed).items():
            try:
                model.fit(xtr, y_tr)
                preds = model.predict(xte)
                if task_type == 'regression' and ts:
                    yt = ts.inverse_transform(y_te.reshape(-1,1)).flatten()
                    pe = ts.inverse_transform(preds.reshape(-1,1)).flatten()
                else: yt, pe = y_te, preds
                score = accuracy_score(yt, pe)*100 if task_type=='classification' else r2_score(yt, pe)*100
                rows.append({'Feature_Set': fs, 'Model': mn, metric: score, 'Seed': seed})
            except: pass
    return pd.DataFrame(rows)

def load_datasets():
    datasets = {}
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for name, loader in [('wine', load_wine), ('iris', load_iris),
                          ('breast_cancer', load_breast_cancer)]:
        d = loader()
        datasets[name] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                          'target': pd.Series(d.target), 'task_type': 'classification'}

    d = load_diabetes()
    datasets['diabetes'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                            'target': pd.Series(d.target), 'task_type': 'regression'}
    try:
        d = fetch_california_housing()
        datasets['california_housing'] = {'features': pd.DataFrame(d.data, columns=d.feature_names),
                                          'target': pd.Series(d.target), 'task_type': 'regression'}
    except: pass

    # File-based datasets
    for ds_name, path, task, target_col, load_fn in [
        ('insurance', os.path.join(base, 'dataset/IN/insurance.csv'), 'regression', 'charges', None),
        ('churn', os.path.join(base, 'dataset/CH/churn.csv'), 'classification', None, None),
        ('credit_default', os.path.join(base, 'dataset/DC/default of credit card clients.csv'), 'classification', None, None),
    ]:
        try:
            if os.path.exists(path):
                data = pd.read_csv(path)
                if ds_name == 'insurance':
                    tc = next((c for c in ['charges','premium','cost'] if c in data.columns), None)
                    if tc: datasets[ds_name] = {'features': data.drop(tc, axis=1), 'target': data[tc], 'task_type': 'regression'}
                elif ds_name == 'churn':
                    tc = next((c for c in ['Churn','churn','Exited'] if c in data.columns), None)
                    if tc: datasets[ds_name] = {'features': data.drop(tc, axis=1), 'target': data[tc], 'task_type': 'classification'}
                elif ds_name == 'credit_default':
                    datasets[ds_name] = {'features': data.iloc[:,:-1], 'target': data.iloc[:,-1], 'task_type': 'classification'}
        except: pass

    # Adult
    try:
        tp, tep = os.path.join(base, 'dataset/AD/adult.data'), os.path.join(base, 'dataset/AD/adult.test')
        if os.path.exists(tp) and os.path.exists(tep):
            cols = ['age','workclass','fnlwgt','education','education-num','marital-status',
                    'occupation','relationship','race','sex','capital-gain','capital-loss',
                    'hours-per-week','native-country','income']
            tr = pd.read_csv(tp, header=None, na_values=' ?'); tr.columns = cols
            te = pd.read_csv(tep, header=None, na_values=' ?', skiprows=1); te.columns = cols
            te['income'] = te['income'].str.rstrip('.')
            data = pd.concat([tr, te]).dropna().reset_index(drop=True)
            data['income'] = (data['income'] == ' >50K').astype(int)
            datasets['adult'] = {'features': data.drop('income', axis=1), 'target': data['income'], 'task_type': 'classification'}
    except: pass

    # German Credit, Abalone via ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo
        g = fetch_ucirepo(id=144)
        f, t = g.data.features, g.data.targets.iloc[:,0] if isinstance(g.data.targets, pd.DataFrame) else g.data.targets
        if set(sorted(t.unique())) == {1,2}: t = (t==1).astype(int)
        datasets['german_credit'] = {'features': f, 'target': t, 'task_type': 'classification'}
    except: pass

    try:
        from ucimlrepo import fetch_ucirepo
        ab = fetch_ucirepo(id=1)
        f, t = ab.data.features, ab.data.targets.iloc[:,0] if isinstance(ab.data.targets, pd.DataFrame) else ab.data.targets
        c = pd.concat([f, t.to_frame('rings')], axis=1).dropna()
        datasets['abalone'] = {'features': c.iloc[:,:-1], 'target': c.iloc[:,-1], 'task_type': 'regression'}
    except: pass

    print(f"Loaded {len(datasets)} datasets")
    return datasets

# ============================================================================
# Main Runner
# ============================================================================

def run_dataset(name, data, device, epochs=150):
    features, target, task_type = data['features'], data['target'], data['task_type']
    X, y, ts = preprocess(features, target, task_type)
    seeds = FIXED_SEEDS.get(name, [42, 123, 456, 789, 1024])
    n_features = X.shape[1]
    n_classes = len(np.unique(y)) if task_type == 'classification' else 1
    G = min(4, max(n_features, 2))

    print(f"\n{'='*60}")
    print(f"[MPT] {name.upper()} | {task_type} | N={len(y)} D={n_features} G={G}")
    print(f"{'='*60}")

    all_res = []
    for si, seed in enumerate(seeds):
        print(f"  Seed {si+1}/{len(seeds)} ({seed})", end=" ... ", flush=True)
        t0 = time.time()
        np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

        stratify = y if task_type == 'classification' else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=stratify)

        model = MPT(n_features, n_classes, task_type, max_groups=G, embed_dim=64).to(device)
        criterion = MultiPerspectiveLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

        bs = 256 if len(y_tr) < 1000 else 512 if len(y_tr) < 10000 else 1024
        loader = DataLoader(SimpleDataset(X_tr, y_tr), batch_size=bs, shuffle=True, pin_memory=True)

        for epoch in tqdm(range(epochs), desc=f"Training", leave=False):
            model.train()
            for feats, tgts in loader:
                feats, tgts = feats.to(device), tgts.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    out = model(feats, training=True)
                    loss, _ = criterion(out, tgts, task_type)
                if torch.isnan(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

        nf_tr, masks_tr = model.generate_features(X_tr, bs, device)
        nf_te, _ = model.generate_features(X_te, bs, device)

        var = np.var(nf_tr, axis=0)
        active = var > 1e-6
        nf_tr_f, nf_te_f = nf_tr[:, active], nf_te[:, active]

        res = evaluate(X_tr, y_tr, X_te, y_te, nf_tr_f, nf_te_f, task_type, seed, ts)
        all_res.append(res)

        elapsed = time.time() - t0
        avg_mask = np.mean(masks_tr, axis=0)
        print(f"done ({elapsed:.1f}s) active={active.sum()}/{G}")

        del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None

    df = pd.concat(all_res, ignore_index=True)
    metric = "Accuracy" if task_type == 'classification' else "R2"
    grouped = df.groupby(['Feature_Set', 'Model'])[metric].agg(['mean', 'std'])
    grouped['fmt'] = grouped.apply(lambda r: f"{r['mean']:.2f}+/-{r['std']:.2f}", axis=1)

    print(f"\n  Results ({metric}):")
    for (fs, mn), row in grouped.iterrows():
        print(f"    {fs:12s} | {mn:8s} | {row['fmt']}")

    return grouped, df


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"MPT Experiment | Device: {device}")

    datasets = load_datasets()
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)

    all_summaries = {}
    for name, data in datasets.items():
        try:
            summary, raw = run_dataset(name, data, device, epochs=150)
            all_summaries[name] = summary
            raw.to_csv(os.path.join(results_dir, f'{name}_raw.csv'), index=False)
        except Exception as e:
            print(f"\nERROR on {name}: {e}")
            import traceback; traceback.print_exc()

    print(f"\n{'='*60}")
    print("FINAL SUMMARY (MPT)")
    print(f"{'='*60}")
    rows = []
    for name, summary in all_summaries.items():
        task = datasets[name]['task_type']
        metric = "Accuracy" if task == 'classification' else "R2"
        print(f"\n{name.upper()} ({metric}):")
        for (fs, mn), row in summary.iterrows():
            print(f"  {fs:12s} | {mn:8s} | {row['fmt']}")
            rows.append({'Dataset': name, 'Feature_Set': fs, 'Model': mn,
                         'Mean': row['mean'], 'Std': row['std'], 'Formatted': row['fmt']})
    pd.DataFrame(rows).to_csv(os.path.join(results_dir, 'full_summary.csv'), index=False)
    print(f"\nResults saved to {results_dir}/")


if __name__ == "__main__":
    main()
