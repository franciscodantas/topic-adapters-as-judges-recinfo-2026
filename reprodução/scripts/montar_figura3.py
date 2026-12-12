import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "resultados" / "figura3"
SIZES = (64, 128, 192, 256)
PANELS = {
    "f1": "F1",
    "precision": "Precisão",
    "recall": "Revocação",
    "accuracy": "Acurácia",
}
COLLECTIONS = {
    "dl19": ("DL19 · retreinado", "#3C93AF", 29),
    "dl20": ("DL20 · retreinado", "#D86450", 28),
    "robust04": ("Robust04 · predições publicadas", "#728D52", 48),
}


def load_results(corrected=False):
    robust_path = FOLDER / "figura3-robust04-metricas.parquet"
    robust = pd.read_parquet(robust_path, columns=["query_id", "train_size", *PANELS])
    groups = {}
    missing_dl19 = []
    for collection, (_, _, expected_topics) in COLLECTIONS.items():
        for size in SIZES:
            if collection == "robust04":
                path = robust_path
                rows = robust.loc[robust["train_size"].eq(size)]
            elif corrected:
                path = ROOT / "predicoes" / "treinos" / f"outputs_{collection}_{size}_normalizacao_lote"
                records = [
                    json.loads(metrics.read_bytes())
                    for metrics in sorted(path.glob("*/metrics.json"))
                ]
                if len(records) != expected_topics or any(
                    row.get("requested_train_size") != size
                    or row.get("collection") != collection
                    or row.get("loss_normalization") != "effective_batch_weight_sum"
                    or not row.get("reference_split_verified")
                    for row in records
                ):
                    raise ValueError(f"Resultados corrigidos incompletos ou incompatíveis em {path.name}.")
                rows = pd.DataFrame(records)
            else:
                path = FOLDER / f"figura3-{collection}-{size}.csv"
                if collection == "dl19" and not path.is_file():
                    missing_dl19.append(size)
                    continue
                rows = pd.read_csv(path, dtype={"query_id": str}, encoding="utf-8-sig")
                if not rows["requested_train_size"].eq(size).all():
                    raise ValueError(f"Tamanho de treino incompatível em {path.name}.")

            if collection == "dl19" and len(rows) < expected_topics:
                missing_dl19.append(size)
                continue
            if len(rows) != expected_topics or rows["query_id"].nunique() != expected_topics:
                raise ValueError(f"Esperados {expected_topics} tópicos únicos para {size} em {path.name}.")
            scores = rows.loc[:, list(PANELS)].apply(pd.to_numeric)
            if not (scores.ge(0) & scores.le(1)).all().all():
                raise ValueError(f"Métricas ausentes ou fora de [0, 1] em {path.name}, tamanho {size}.")
            groups[collection, size] = scores
    return groups, missing_dl19


def draw_figure(groups, missing_dl19, corrected=False):
    figure, axes = plt.subplots(1, 4, figsize=(12.6, 5.0), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.085, right=0.99, top=0.78, bottom=0.18, wspace=0.12)
    figure.suptitle("Desempenho dos adaptadores por tamanho de treino", y=0.96, fontsize=15)
    figure.legend(
        handles=[Patch(facecolor=color, edgecolor="#333333",
                       label=label.replace("retreinado", "perda corrigida") if corrected else label)
                 for label, color, _ in COLLECTIONS.values()],
        loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=3, frameon=False,
    )

    for axis, (metric, label) in zip(axes, PANELS.items()):
        for offset, (collection, (_, color, _)) in zip((-0.23, 0, 0.23), COLLECTIONS.items()):
            for position, size in enumerate(SIZES):
                scores = groups.get((collection, size))
                if scores is None:
                    continue
                axis.boxplot(
                    scores[metric],
                    vert=False,
                    positions=[position + offset],
                    widths=0.18,
                    manage_ticks=False,
                    patch_artist=True,
                    showfliers=False,
                    boxprops={"facecolor": color, "alpha": 0.8, "linewidth": 0.8},
                    medianprops={"color": "#17212B", "linewidth": 1.1},
                    whiskerprops={"color": "#333333", "linewidth": 0.8},
                    capprops={"color": "#333333", "linewidth": 0.8},
                )
        axis.set_title(label, fontweight="semibold", pad=8)
        # Leave room for boxes that collapse to a line at 0 or 1.
        axis.set_xlim(-0.025, 1.025)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,50", "0,75", "1"])
        axis.set_yticks(range(len(SIZES)), [str(size) for size in SIZES])
        axis.grid(axis="x", color="#E0E4E8", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylim(len(SIZES) - 0.55, -0.55)
    axes[0].set_ylabel("Exemplos de treino solicitados por tópico")
    one_line = "Cada caixa resume uma distribuição de métricas por tópico."
    if corrected:
        one_line += " No DL20 com 192 exemplos, 24 tópicos também passaram a usar workers persistentes."
    elif missing_dl19:
        missing = ", ".join(map(str, missing_dl19))
        one_line += f" DL19 ainda sem lotes completos para {missing}."
    figure.text(0.085, 0.06, one_line, fontsize=9, color="#415063")
    output = FOLDER / ("figura3-reproducao-corrigida.png" if corrected else "figura3-reproducao.png")
    figure.savefig(output, dpi=240, facecolor="white")
    plt.close(figure)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monta os quatro painéis da Figura 3.")
    parser.add_argument("--corrigida", action="store_true", help="Usa os retreinos com perda corrigida.")
    args = parser.parse_args()
    results, missing = load_results(corrected=args.corrigida)
    for (collection, size), scores in results.items():
        print(f"{collection.upper()} / {size}: {len(scores)} tópicos.")
    print(f"Figura salva em {draw_figure(results, missing, corrected=args.corrigida)}")
