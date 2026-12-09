"""図の共通設定と保存。スライドに貼る図はすべてここ経由で outputs/figures に出す。"""

from pathlib import Path

import japanize_matplotlib  # noqa: F401  日本語フォント
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
COLORS = {
    "ETTh1": "#2E5EAA",
    "ETTh2": "#D9822B",
    "model": "#2E5EAA",
    "base": "#9AA5B1",
    "threshold": "#C23B22",
}

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
    }
)


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=160)
    plt.close(fig)
    return path


def save_table(df, name: str) -> Path:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=True)
    return path
