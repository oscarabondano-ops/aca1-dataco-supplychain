"""Descarga reproducible del dataset DataCo Smart Supply Chain (órdenes ERP + access logs).

Funciona sin claves manuales tanto en VS Code (local) como en Google Colab mediante kagglehub.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub


DATASET_SLUG = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"
REQUIRED_FILES = [
    "DataCoSupplyChainDataset.csv",
    "tokenized_access_logs.csv",
    "DescriptionDataCoSupplyChain.csv",
]


def ensure_dataco_dataset(data_dir: str | Path = "data") -> Path:
    """Asegura que los CSV oficiales de DataCo estén disponibles en `data_dir`."""
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    missing = [f for f in REQUIRED_FILES if not (target_dir / f).exists()]
    if not missing:
        print(f"[OK] Archivos ya presentes en {target_dir.resolve()}")
        return target_dir

    print(f"Descargando dataset '{DATASET_SLUG}' con kagglehub...")
    cache_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"Descarga completada en caché: {cache_path}")

    for csv_file in cache_path.rglob("*.csv"):
        dest = target_dir / csv_file.name
        if not dest.exists():
            shutil.copy2(csv_file, dest)
            print(f"  -> Copiado: {csv_file.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")

    return target_dir


if __name__ == "__main__":
    ensure_dataco_dataset()
