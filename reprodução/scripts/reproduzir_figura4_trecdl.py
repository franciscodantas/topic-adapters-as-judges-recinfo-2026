"""Recompute the DL19 and DL20 panels using the original pooling protocol."""

import argparse
import json
import random
import runpy
from pathlib import Path

import ir_datasets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from trectools import TrecEval, TrecQrel, TrecRun

REPRO = Path(__file__).resolve().parents[1]
ROOT = REPRO.parent
PROTOCOL = runpy.run_path(str(ROOT / "scripts/eval_trecdl_shallow.py"))
DEPTHS = [5, 10, 50]
SIZES = [64, 128, 192, 256]
SEED = 159410123
OUT = REPRO / "resultados/figura4"
DISCOUNT = 1 / np.log2(np.arange(2, max(DEPTHS) + 2))


def evaluate(year):
    dataset = ir_datasets.load(f"msmarco-passage/trec-dl-20{year}/judged")
    human = pd.DataFrame(dataset.qrels_iter()).query("query_id in @PROTOCOL['TOPICS']")
    topics = sorted(human.query_id.unique())
    human = human.set_index(["query_id", "doc_id"])["relevance"].gt(0)
    predictions = {}
    for size in SIZES:
        if year == 19:
            folder = REPRO / f"predicoes/treinos/outputs_dl19_{size}_normalizacao_lote"
            qrels = pd.concat([
                pd.read_json(path, lines=True, dtype={"query_id": str, "doc_id": str})
                for path in sorted(folder.rglob("predictions.json"))
            ], ignore_index=True)
        else:
            qrels = pd.read_parquet(ROOT / f"data/processed/trecdl-shallow-qrels-{size}.parquet")
        qrels = qrels.loc[qrels.query_id.isin(topics)]
        if set(qrels.query_id) != set(topics):
            raise ValueError(f"Predictions do not cover all DL{year} topics at {size} examples.")
        values = qrels.set_index(["query_id", "doc_id"])["relevance"]
        if not values.index.is_unique:
            raise ValueError(f"Duplicate predictions for DL{year} at {size} examples.")
        predictions[size] = values.ge(0.5)

    folder = REPRO / f"data/external/dl{year}-passages-runs-oficiais"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(entry["run"] for entry in manifest)
    if len(set(names)) != {19: 37, 20: 59}[year]:
        raise ValueError(f"Unexpected number of DL{year} submissions.")
    ranked = []
    for name in names:
        run = TrecRun(str(folder / f"input.{name}.gz"))
        top = run.run_data.loc[run.run_data["query"].isin(topics)].groupby("query").head(100)
        by_topic = {q: g.docid.to_list() for q, g in top.groupby("query")}
        ranked.append([by_topic.get(topic, []) for topic in topics])
    rows = []
    rng = random.Random(SEED)
    # Dense indices are local to each topic. The last row entry is padding.
    matrices = []
    for topic, lists in zip(topics, zip(*ranked)):
        pool = set().union(*lists)
        documents = sorted(pool.union(human.loc[topic].index))
        ids = {doc: i for i, doc in enumerate(documents)}
        pad = len(ids)
        idx = np.full((len(names), 100), pad, dtype=int)
        for i, docs in enumerate(lists):
            idx[i, :len(docs)] = [ids[doc] for doc in docs]
        labels = human.loc[topic].reindex(documents, fill_value=False).to_numpy()
        pairs = pd.MultiIndex.from_product([[topic], documents])
        predicted = [
            values.reindex(pairs, fill_value=False).to_numpy(dtype=bool)
            for values in predictions.values()
        ]
        in_pool = np.zeros(pad + 1, dtype=bool)
        in_pool[idx] = True
        in_pool[pad] = False
        matrices.append((idx, np.r_[labels, False], np.pad(predicted, ((0, 0), (0, 1))), in_pool))

    def ndcg(indices, labels):
        retrieved = labels[indices[:, :max(DEPTHS)]]
        dcg = (retrieved * DISCOUNT).cumsum(axis=1)[:, np.array(DEPTHS) - 1]
        ideal = np.r_[0, DISCOUNT.cumsum()][np.minimum(DEPTHS, labels.sum())]
        # TrecEval.get_ndcg omits run/topic scores with no relevant hit.
        return np.divide(dcg, ideal, out=np.full_like(dcg, np.nan), where=(dcg > 0) & (ideal > 0))

    oracle = np.stack([ndcg(idx, labels) for idx, labels, _, _ in matrices])
    sample_run = TrecRun(str(folder / f"input.{names[0]}.gz"))
    qrel = TrecQrel()
    qrel.qrels_data = human.rename("rel").reset_index().rename(
        columns={"query_id": "query", "doc_id": "docid"}
    )
    for k, depth in enumerate(DEPTHS):
        reference = TrecEval(sample_run, qrel).get_ndcg(depth=depth, per_query=True)
        np.testing.assert_allclose(
            oracle[:, 0, k], reference.reindex(topics).iloc[:, 0].to_numpy(dtype=float), atol=1e-14
        )

    selections = []
    for iteration in range(PROTOCOL["NUM_ITER"]):
        for rate in PROTOCOL["RATIOS"]:
            chosen = rng.sample(range(len(names)), int(len(names) * rate))
            holdout = np.array([i for i in range(len(names)) if i not in chosen])
            selections.append({"iteration": iteration, "rate": rate,
                               "pool_runs": [names[i] for i in chosen]})
            scores = []
            for idx, labels, predicted, in_pool in matrices:
                judged = np.zeros_like(in_pool)
                judged[idx[chosen]] = True
                judged[-1] = False
                baseline = labels & judged
                hybrids = np.where(judged, labels, predicted) & in_pool
                scores.append([ndcg(idx[holdout], rel) for rel in [baseline, *hybrids]])
            with np.errstate(invalid="ignore", divide="ignore"):
                scores = np.array(scores)
                count = np.isfinite(scores).sum(axis=0)
                mean = np.nansum(scores, axis=0) / count
                reference = oracle[:, holdout, :]
                reference = np.nansum(reference, axis=0) / np.isfinite(reference).sum(axis=0)
            for source, means in zip(["filled_0", *map(str, SIZES)], mean):
                for depth, a, b in zip(DEPTHS, means.T, reference.T):
                    valid = np.isfinite(a) & np.isfinite(b)
                    rho = spearmanr(a[valid], b[valid]).statistic if valid.sum() > 1 else np.nan
                    rows.append((year, iteration, rate, len(chosen), source, depth, valid.sum(), rho))
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["dl", "iteration", "rate", "pool_runs", "source", "depth",
                                         "evaluated_runs", "rho"])
    frame.to_csv(OUT / f"dl{year}-correlacoes.csv", index=False)
    (OUT / f"dl{year}-amostras.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    print(f"DL{year}: {len(topics)} topics, {len(names)} submissions, {len(frame)} correlations")
    return frame


def plot(data):
    years = sorted(data.dl.unique())
    fig, axes = plt.subplots(len(years), 6, figsize=(14, 3 * len(years)), squeeze=False, layout="constrained")
    colors = ["#4c78a8", "#8b6bb3", "#e2a63b", "#75a270", "#e57667"]
    rng = np.random.default_rng(SEED)
    summary = []
    for row, year in enumerate(years):
        for i, depth in enumerate(DEPTHS):
            subset = data[(data.dl == year) & (data.depth == depth)]
            low = .7
            for source, color in zip(["filled_0", *map(str, SIZES)], colors):
                group = subset[subset.source == source]
                points = []
                for rate, observations in group.groupby("rate"):
                    values = observations.rho.dropna().to_numpy()
                    if not len(values):
                        continue
                    lo, hi = np.percentile(rng.choice(values, (1000, len(values))).mean(axis=1), [2.5, 97.5])
                    points.append((rate, values.mean(), lo, hi))
                    summary.append((year, depth, source, rate, len(values), values.mean(), lo, hi))
                x, y, lo, hi = np.array(points).T
                low = min(low, lo[x <= .1].min())
                for zoom in (0, 1):
                    ax = axes[row, 2 * i + zoom]
                    sel = (x >= .1) & (x <= .8) if zoom else x <= .1
                    ax.plot(x[sel], y[sel], color=color, linestyle="--" if source == "filled_0" else "-",
                            label="Baseline" if source == "filled_0" else source)
                    ax.fill_between(x[sel], lo[sel], hi[sel], color=color, alpha=.15)
            for zoom in (0, 1):
                ax = axes[row, 2 * i + zoom]
                label = "DL19 (adaptado)" if year == 19 else "DL20"
                ax.set(title=f"{label} · nDCG@{depth}", ylim=(.95 if zoom else low - .02, 1.002))
                ax.grid(alpha=.2)
        axes[row, 0].set_ylabel("Spearman ρ")
    fig.supxlabel("Fração de submissões usada para formar o pool")
    axes[-1, -1].legend(loc="lower right", fontsize="small")
    fig.savefig(OUT / "figura4-dl19-dl20.png", dpi=200)
    fig.savefig(OUT / "figura4-dl19-dl20.pdf")
    pd.DataFrame(summary, columns=["dl", "depth", "source", "rate", "n", "mean", "ci_low", "ci_high"]).to_csv(
        OUT / "resumo.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ano", type=int, choices=[19, 20], nargs="+", default=[19, 20])
    plot(pd.concat([evaluate(year) for year in parser.parse_args().ano]))
