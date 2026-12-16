"""Memory-Safe 5-Fold PyTorch Tabular ResNet-MLP Trainer (Non-Tree Diversity) with Repro Audit."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.metrics import compute_macro_f1, compute_per_class_f1
from shared.seeding import seed_everything
from shared.utils import timer
from task_1.src.config import (
    FOLDS_PATH,
    ID2LABEL,
    MODELS_DIR,
    N_FOLDS,
    NUM_CLASSES,
    OOF_DIR,
    PREDS_DIR,
    SEED,
    TARGET_CLASSES,
)
from task_1.src.entity_features import build_or_load_fold_entity_features
from task_1.src.features import (
    DECOY_AND_NOISE_COLS,
    HIGH_VAR_NOMINAL_CATS,
    InFoldFeatureTransformer,
    prepare_feature_parquets,
)
from task_1.src.optimize_f1 import fit_macro_f1_multipliers


class InFoldNumericScaler:
    """Strictly in-fold signed-log1p + median imputation + standardization + clipping."""

    def __init__(self) -> None:
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.nan_cols: np.ndarray | None = None
        self.log_cols: np.ndarray | None = None

    def fit_transform(self, x_num: np.ndarray) -> np.ndarray:
        # Identify columns with missing values in train_fold
        self.nan_cols = np.where(np.isnan(x_num).any(axis=0))[0]
        nan_ind = np.isnan(x_num[:, self.nan_cols]).astype(np.float32) if len(self.nan_cols) > 0 else None

        self.medians = np.nanmedian(x_num, axis=0).astype(np.float32)
        self.medians = np.where(np.isnan(self.medians), 0.0, self.medians)

        x = x_num.copy()
        nan_mask = np.isnan(x)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            x[rows, cols] = self.medians[cols]

        # Identify heavy-range columns for signed log1p compression
        col_range = np.max(x, axis=0) - np.min(x, axis=0)
        self.log_cols = np.where(col_range > 50.0)[0]
        if len(self.log_cols) > 0:
            sub = x[:, self.log_cols]
            x[:, self.log_cols] = np.sign(sub) * np.log1p(np.abs(sub))

        self.means = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
        self.stds = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
        self.stds = np.where(self.stds < 1e-6, 1.0, self.stds)

        x = np.clip((x - self.means) / self.stds, -8.0, 8.0).astype(np.float32)
        if nan_ind is not None:
            x = np.hstack([x, nan_ind]).astype(np.float32, copy=False)
        return x

    def transform(self, x_num: np.ndarray) -> np.ndarray:
        assert self.medians is not None and self.means is not None and self.stds is not None
        assert self.nan_cols is not None and self.log_cols is not None

        nan_ind = np.isnan(x_num[:, self.nan_cols]).astype(np.float32) if len(self.nan_cols) > 0 else None
        x = x_num.copy()
        nan_mask = np.isnan(x)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            x[rows, cols] = self.medians[cols]

        if len(self.log_cols) > 0:
            sub = x[:, self.log_cols]
            x[:, self.log_cols] = np.sign(sub) * np.log1p(np.abs(sub))

        x = np.clip((x - self.means) / self.stds, -8.0, 8.0).astype(np.float32)
        if nan_ind is not None:
            x = np.hstack([x, nan_ind]).astype(np.float32, copy=False)
        return x


class ResBlock(nn.Module):
    """Pre-Norm Residual MLP block with SiLU activation and dropout."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """Tabular ResNet-MLP combining categorical entity embeddings and scaled numerics."""

    def __init__(
        self,
        num_in_dim: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 256,
        dropout: float = 0.20,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(card + 1, min(16, max(4, (card + 2) // 2)))
                for card in cat_cardinalities
            ]
        )
        emb_total_dim = sum(e.embedding_dim for e in self.embeddings)
        in_dim = num_in_dim + emb_total_dim

        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.res1 = ResBlock(hidden_dim, dropout)
        self.res2 = ResBlock(hidden_dim, dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1) if embs else x_num
        h = self.input_layer(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def _prep_cat_indices(raw_cat: np.ndarray, card_list: list[int]) -> np.ndarray:
    """Map negative missing/unseen codes (-1/-2) to OOV index `card` per column."""
    out = raw_cat.astype(np.int64, copy=True)
    for j, card in enumerate(card_list):
        col = out[:, j]
        col[(col < 0) | (col >= card)] = card
    return out


@torch.no_grad()
def _predict_batches(
    model: TabularResNet,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    batch_size: int = 16384,
) -> np.ndarray:
    model.eval()
    n = len(x_num)
    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bx_n = torch.from_numpy(x_num[start:end])
        bx_c = torch.from_numpy(x_cat[start:end])
        logits = model(bx_n, bx_c)
        probs[start:end] = F.softmax(logits, dim=1).numpy()
    return probs


def predict_from_artifact(
    artifact_path: Path,
    test_parquet_path: Path,
    folds: np.ndarray,
    y_true: np.ndarray,
    tr_pq: Path,
) -> np.ndarray:
    """Load saved PyTorch .pt bundle and run deterministic 5-fold ensemble inference."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "InFoldNumericScaler"):
        setattr(main_mod, "InFoldNumericScaler", InFoldNumericScaler)
    ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
    drop_cols = set(ckpt["drop_cols"])
    fold_indices = ckpt["fold_indices"]
    n_num_raw = len(ckpt["num_cols"])
    hidden_dim = int(ckpt["hidden_dim"])
    dropout = float(ckpt["dropout"])

    base_test_pl = pl.read_parquet(test_parquet_path)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for idx_in_list, f_idx in enumerate(fold_indices):
        _, _, te_ent = build_or_load_fold_entity_features(
            f_idx, folds, y_true, tr_pq, test_parquet_path, use_cache=True
        )
        cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
        del te_ent

        transformer = ckpt["transformers"][idx_in_list]
        scaler = ckpt["scalers"][idx_in_list]
        cat_cards = ckpt["cat_cards_per_fold"][idx_in_list]
        num_in_dim = int(ckpt["num_in_dims"][idx_in_list])

        x_te_all = transformer.transform(cur_te_pl)
        del cur_te_pl
        x_te_num = scaler.transform(x_te_all[:, :n_num_raw])
        x_te_cat = _prep_cat_indices(x_te_all[:, n_num_raw:], cat_cards)
        del x_te_all

        model = TabularResNet(num_in_dim, cat_cards, hidden_dim=hidden_dim, dropout=dropout)
        model.load_state_dict(ckpt["state_dicts"][idx_in_list])
        probs = _predict_batches(model, x_te_num, x_te_cat)
        test_probs += probs / len(fold_indices)
        del x_te_num, x_te_cat, model
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-Fold PyTorch Tabular ResNet-MLP Trainer for Task 1")
    parser.add_argument("--exp-name", type=str, default="v08_resnet")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--n-threads", type=int, default=10)
    parser.add_argument("--fold-only", type=int, default=-1)
    parser.add_argument("--verify-reload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)
    torch.set_num_threads(args.n_threads)
    print("=" * 80)
    print(
        f"TASK 1 PYTORCH RESNET-MLP | exp={args.exp_name} | hidden={args.hidden_dim} "
        f"| dropout={args.dropout} | lr={args.lr} | bs={args.batch_size} | epochs={args.epochs}"
    )
    print("=" * 80)

    folds_pl = pl.read_parquet(FOLDS_PATH)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    customer_ids = folds_pl["customer_id"].to_numpy()
    del folds_pl
    gc.collect()

    tr_pq, te_pq, base_num_cols, base_cat_cols = prepare_feature_parquets("relational", use_cache=True)
    drop_cols = set(DECOY_AND_NOISE_COLS) | set(HIGH_VAR_NOMINAL_CATS)
    num_cols = [c for c in base_num_cols if c not in drop_cols]
    cat_cols = [c for c in base_cat_cols if c not in drop_cols]

    tr_e0, _, _ = build_or_load_fold_entity_features(0, folds, y_true, tr_pq, te_pq, use_cache=True)
    entity_cols = tr_e0.columns
    del tr_e0
    gc.collect()

    num_cols = num_cols + entity_cols
    n_num_raw = len(num_cols)
    select_base_cols = [c for c in (base_num_cols + base_cat_cols) if c not in drop_cols]

    n_train = len(y_true)
    oof_probs = np.zeros((n_train, NUM_CLASSES), dtype=np.float32)
    state_dicts: list[dict] = []
    fold_transformers: list[InFoldFeatureTransformer] = []
    fold_scalers: list[InFoldNumericScaler] = []
    cat_cards_per_fold: list[list[int]] = []
    num_in_dims: list[int] = []
    fold_scores: list[float] = []
    fold_logloss: list[float] = []
    unseen_cust_mask = np.zeros(n_train, dtype=bool)
    run_folds = [args.fold_only] if args.fold_only >= 0 else list(range(N_FOLDS))

    criterion = nn.CrossEntropyLoss()

    with timer(f"PyTorch ResNet Training ({args.exp_name})"):
        for fold_idx in run_folds:
            seed_everything(SEED + fold_idx)
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]

            tr_cust_set = set(customer_ids[tr_idx])
            va_unseen = np.array([c not in tr_cust_set for c in customer_ids[va_idx]], dtype=bool)
            unseen_cust_mask[va_idx] = va_unseen

            tr_ent, va_ent, _ = build_or_load_fold_entity_features(
                fold_idx, folds, y_true, tr_pq, te_pq, use_cache=True
            )
            fold_lf = pl.DataFrame({"_fold": folds}).lazy()

            tr_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") != fold_idx)
                .drop("_fold")
                .collect()
            )
            tr_pl = pl.concat([tr_pl, tr_ent], how="horizontal")
            del tr_ent
            gc.collect()

            transformer = InFoldFeatureTransformer(num_cols=num_cols, cat_cols=cat_cols)
            x_tr_all = transformer.fit_transform(tr_pl)
            del tr_pl
            gc.collect()

            cat_cards = [
                max((int(v) for v in transformer.cat_mappings[c].values()), default=0) + 1
                for c in cat_cols
            ]
            from task_1.src.train_nn import InFoldNumericScaler as CleanNumericScaler
            scaler = CleanNumericScaler()
            x_tr_num = scaler.fit_transform(x_tr_all[:, :n_num_raw])
            x_tr_cat = _prep_cat_indices(x_tr_all[:, n_num_raw:], cat_cards)
            del x_tr_all
            gc.collect()

            va_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") == fold_idx)
                .drop("_fold")
                .collect()
            )
            va_pl = pl.concat([va_pl, va_ent], how="horizontal")
            del va_ent
            gc.collect()

            x_va_all = transformer.transform(va_pl)
            del va_pl
            gc.collect()
            x_va_num = scaler.transform(x_va_all[:, :n_num_raw])
            x_va_cat = _prep_cat_indices(x_va_all[:, n_num_raw:], cat_cards)
            del x_va_all
            gc.collect()

            y_tr = y_true[tr_idx].astype(np.int64)
            y_va = y_true[va_idx].astype(np.int64)

            num_in_dim = x_tr_num.shape[1]
            model = TabularResNet(
                num_in_dim=num_in_dim,
                cat_cardinalities=cat_cards,
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=1e-5
            )

            best_ll = float("inf")
            best_state = None
            best_probs = None
            wait = 0
            rng = np.random.default_rng(SEED + fold_idx)
            n_tr = len(x_tr_num)

            for epoch in range(1, args.epochs + 1):
                model.train()
                perm = rng.permutation(n_tr)
                for start in range(0, n_tr, args.batch_size):
                    idx_b = perm[start : start + args.batch_size]
                    bx_n = torch.from_numpy(x_tr_num[idx_b])
                    bx_c = torch.from_numpy(x_tr_cat[idx_b])
                    by = torch.from_numpy(y_tr[idx_b])
                    optimizer.zero_grad()
                    logits = model(bx_n, bx_c)
                    loss = criterion(logits, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                scheduler.step()

                va_probs = _predict_batches(model, x_va_num, x_va_cat)
                va_ll = float(-np.mean(np.log(np.clip(va_probs[np.arange(len(y_va)), y_va], 1e-7, 1.0))))
                va_f1 = compute_macro_f1(y_va, np.argmax(va_probs, axis=1))
                print(f"    [Fold {fold_idx} Ep {epoch:2d}] val_LogLoss={va_ll:.5f} | val_F1={va_f1:.5f}")

                if va_ll < best_ll - 1e-5:
                    best_ll = va_ll
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_probs = va_probs
                    wait = 0
                else:
                    wait += 1
                    if wait >= args.patience:
                        break

            assert best_state is not None and best_probs is not None
            del x_tr_num, x_tr_cat, x_va_num, x_va_cat, model, optimizer, scheduler
            gc.collect()

            oof_probs[va_idx] = best_probs
            va_preds = np.argmax(best_probs, axis=1)
            fold_f1 = compute_macro_f1(y_va, va_preds)
            unseen_f1 = compute_macro_f1(y_va[va_unseen], va_preds[va_unseen])
            fold_scores.append(fold_f1)
            fold_logloss.append(best_ll)
            print(
                f"  [Fold {fold_idx}] Best LogLoss={best_ll:.5f} | Macro F1={fold_f1:.5f} "
                f"| Unseen-Cust F1={unseen_f1:.5f}"
            )

            state_dicts.append(best_state)
            fold_transformers.append(transformer)
            fold_scalers.append(scaler)
            cat_cards_per_fold.append(cat_cards)
            num_in_dims.append(num_in_dim)

    if args.fold_only >= 0:
        va_idx = np.where(folds == args.fold_only)[0]
        va_probs = oof_probs[va_idx]
        y_va = y_true[va_idx]
        w_tmp = fit_macro_f1_multipliers(va_probs, y_va)
        opt_f1 = compute_macro_f1(y_va, np.argmax(va_probs * w_tmp[None, :], axis=1))
        print(f"\n[FOLD {args.fold_only} DIAGNOSTIC] Opt-F1 = {opt_f1:.5f}")
        return

    oof_preds = np.argmax(oof_probs, axis=1)
    overall_f1 = compute_macro_f1(y_true, oof_preds)
    unseen_overall_f1 = compute_macro_f1(y_true[unseen_cust_mask], oof_preds[unseen_cust_mask])
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    mean_ll = float(np.mean(fold_logloss))
    per_class = compute_per_class_f1(y_true, oof_preds, TARGET_CLASSES)

    print("\n" + "-" * 80)
    print(f"ResNet-MLP OOF LogLoss (Mean)             : {mean_ll:.5f}")
    print(f"ResNet-MLP OOF Macro F1 (Overall)         : {overall_f1:.5f}")
    print(f"ResNet-MLP Fold Macro F1 (Mean ± Std)     : {mean_f1:.5f} ± {std_f1:.5f}")
    print(f"ResNet-MLP OOF Macro F1 (Unseen Customers): {unseen_overall_f1:.5f}")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        print(f"  - {cls_name:22s}: F1={per_class[cls_name]:.5f}")

    model_path = MODELS_DIR / f"nn_{args.exp_name}.pt"
    oof_path = OOF_DIR / f"oof_nn_{args.exp_name}.npy"
    test_pred_path = PREDS_DIR / f"test_nn_{args.exp_name}.npy"

    ckpt = {
        "state_dicts": state_dicts,
        "transformers": fold_transformers,
        "scalers": fold_scalers,
        "cat_cards_per_fold": cat_cards_per_fold,
        "num_in_dims": num_in_dims,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "drop_cols": sorted(drop_cols),
        "fold_indices": run_folds,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "id2label": ID2LABEL,
        "seed": SEED,
        "cv_score": overall_f1,
        "cv_logloss": mean_ll,
        "fold_scores": fold_scores,
    }
    torch.save(ckpt, model_path)
    np.save(oof_path, oof_probs)

    with timer("PyTorch ResNet Test Set 5-Fold Inference"):
        test_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
    np.save(test_pred_path, test_probs)
    print(f"\n[SAVED] PyTorch ckpt -> {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[SAVED] OOF probs    -> {oof_path}")
    print(f"[SAVED] Test probs   -> {test_pred_path}")

    if args.verify_reload:
        with timer("Verify PyTorch reload consistency"):
            reloaded_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
            max_abs_diff = float(np.max(np.abs(reloaded_probs - test_probs)))
            print(f"  Reload vs In-Memory Test Probs max_abs_diff = {max_abs_diff:.2e}")
            assert max_abs_diff < 1e-6, f"Artifact reload mismatch: {max_abs_diff}"


if __name__ == "__main__":
    main()
