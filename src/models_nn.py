"""Arquitectura de Red Neuronal Profunda (MLP) en PyTorch para predicción de riesgo logístico.

Compatible con ejecución en CPU (VS Code local / Streamlit Cloud) y GPU (Google Colab).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SupplyChainMLP(nn.Module):
    """Perceptrón Multicapa (MLP) con BatchNorm y Dropout para clasificación binaria tabular."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropouts: tuple[float, ...] = (0.30, 0.20, 0.10),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for h_dim, drop in zip(hidden_dims, dropouts):
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop))
            in_features = h_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropouts = dropouts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def _to_dense_float32(X: Any) -> np.ndarray:
    """Convierte matrices dispersas o DataFrames a ndarray float32 contiguo."""
    if hasattr(X, "toarray"):
        arr = X.toarray()
    else:
        arr = np.asarray(X)
    return np.ascontiguousarray(arr, dtype=np.float32)


def train_pytorch_mlp(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
    *,
    hidden_dims: tuple[int, ...] = (128, 64, 32),
    dropouts: tuple[float, ...] = (0.30, 0.20, 0.10),
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    seed: int = 42,
    device: str | None = None,
    verbose: bool = True,
) -> tuple[SupplyChainMLP, dict[str, list[float]]]:
    """Entrena SupplyChainMLP con Early Stopping y programación de tasa de aprendizaje."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    X_tr = _to_dense_float32(X_train)
    y_tr = np.asarray(y_train, dtype=np.float32)
    X_va = _to_dense_float32(X_val)
    y_va = np.asarray(y_val, dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    model = SupplyChainMLP(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        dropouts=dropouts,
    ).to(dev)

    pos_count = float(np.sum(y_tr == 1))
    neg_count = float(np.sum(y_tr == 0))
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=dev)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(yb)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            tr_correct += int((preds == yb).sum().item())
            tr_total += len(yb)

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                va_correct += int((preds == yb).sum().item())
                va_total += len(yb)

        tr_loss = tr_loss_sum / max(tr_total, 1)
        va_loss = va_loss_sum / max(va_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = va_correct / max(va_total, 1)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        scheduler.step(va_loss)

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or no_improve == patience):
            print(
                f"Época {epoch:02d}/{epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f} | "
                f"train_acc={tr_acc:.4f} val_acc={va_acc:.4f}"
            )

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping activado en la época {epoch} (mejor val_loss={best_val_loss:.4f}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return model, history


def predict_proba_mlp(
    model: SupplyChainMLP,
    X: Any,
    batch_size: int = 4096,
    device: str = "cpu",
) -> np.ndarray:
    """Genera probabilidades de la clase positiva (riesgo de retraso = 1)."""
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    X_arr = _to_dense_float32(X)
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_arr), batch_size):
            xb = torch.from_numpy(X_arr[i : i + batch_size]).to(dev)
            p = torch.sigmoid(model(xb)).cpu().numpy()
            probs.append(p)
    return np.concatenate(probs, axis=0)


def save_mlp_checkpoint(
    model: SupplyChainMLP,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Guarda pesos y arquitectura de la red neuronal en formato .pt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "hidden_dims": model.hidden_dims,
        "dropouts": model.dropouts,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_mlp_checkpoint(path: str | Path, device: str = "cpu") -> tuple[SupplyChainMLP, dict[str, Any]]:
    """Carga un checkpoint .pt de SupplyChainMLP en CPU o GPU."""
    ckpt = torch.load(Path(path), map_location=torch.device(device), weights_only=False)
    model = SupplyChainMLP(
        input_dim=int(ckpt["input_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropouts=tuple(ckpt["dropouts"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt.get("metadata", {})
