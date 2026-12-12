import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


FOLDER = Path(__file__).resolve().parents[1]
QRELS = FOLDER / "data" / "external" / "qrels.robust2004.txt"
QRELS_URL = "https://trec.nist.gov/data/robust/qrels.robust2004.txt"
QRELS_MD5 = "123c2a0ba2ec31178cb1050995dcfdfa"
SIZES = (64, 128, 192, 256)
KEYS = ["query_id", "doc_id"]
METRICS = ["f1", "precision", "recall", "accuracy"]


def load_qrels():
    if QRELS.exists():
        content = QRELS.read_bytes()
    else:
        with urlopen(QRELS_URL, timeout=60) as response:
            content = response.read()
    if hashlib.md5(content, usedforsecurity=False).hexdigest() != QRELS_MD5:
        raise ValueError("O MD5 dos qrels nao corresponde ao arquivo oficial esperado.")
    if not QRELS.exists():
        QRELS.parent.mkdir(parents=True, exist_ok=True)
        pending_path = QRELS.with_suffix(".tmp")
        pending_path.write_bytes(content)
        pending_path.replace(QRELS)

    return pd.read_csv(
        QRELS,
        sep=r"\s+",
        names=["query_id", "iteration", "doc_id", "judgment"],
        dtype={"query_id": str, "doc_id": str, "judgment": int},
        usecols=["query_id", "doc_id", "judgment"],
    )


def notebook_topics():
    path = FOLDER / "notebooks" / "originais" / "eval-robust04-shallow.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if source.startswith("TOPICS ="):
            return set(ast.literal_eval(source.split("=", 1)[1].strip()))
    raise ValueError(f"Lista TOPICS ausente em {path}.")


def audit_topics(qrels, topics):
    counts = (
        qrels.assign(
            relevant=qrels["judgment"].gt(0),
            nonrelevant=qrels["judgment"].eq(0),
        )
        .groupby("query_id")[["relevant", "nonrelevant"]]
        .sum()
    )
    selected = counts.loc[sorted(topics)]
    rule_topics = set(counts.index[counts["relevant"].ge(100)])
    print(f"Artigo: 47 topicos (numero declarado). Notebook: {len(topics)} topicos.")
    print(f"Qrels: {len(rule_topics)} topicos com pelo menos 100 relevantes.")
    print(f"Com pelo menos 100 relevantes e fora do notebook: {', '.join(sorted(rule_topics - topics))}")
    print(f"Estatisticas dos {len(topics)} topicos do notebook (media +/- desvio padrao amostral):")
    for column in ("relevant", "nonrelevant"):
        print(f"  {column}: {selected[column].mean():.2f} +/- {selected[column].std():.2f}")


def load_test_pairs(size, qrels, topics):
    path = FOLDER / "predicoes" / "publicadas" / f"robust04-shallow-qrels-{size}.parquet"
    predictions = pd.read_parquet(path, columns=[*KEYS, "relevance"]).astype(
        {"query_id": str, "doc_id": str}
    )
    selected = predictions.loc[predictions["query_id"].isin(topics)]
    pairs = selected.merge(qrels, on=KEYS, how="left", validate="one_to_one")
    if set(pairs["query_id"]) != topics or pairs[["judgment", "relevance"]].isna().any().any():
        raise ValueError(f"Topico, julgamento ou predicao ausente para o tamanho {size}.")
    print(
        f"{size}: {predictions['query_id'].nunique()} topicos no Parquet, "
        f"{pairs['query_id'].nunique()} selecionados, {len(pairs)} pares com qrel oficial."
    )
    return pairs


def calculate_metrics(pairs, size):
    predicted = pairs["relevance"].gt(0.5)
    relevant = pairs["judgment"].gt(0)
    counts = (
        pairs.assign(
            tp=predicted & relevant,
            fp=predicted & ~relevant,
            tn=~predicted & ~relevant,
            fn=~predicted & relevant,
        )
        .groupby("query_id")[["tp", "fp", "tn", "fn"]]
        .sum()
    )
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    n_test = tp + fp + tn + fn
    return counts.assign(
        dataset="robust04",
        train_size=size,
        n_test=n_test,
        f1=(2 * tp / (2 * tp + fp + fn)).fillna(0),
        precision=(tp / (tp + fp)).fillna(0),
        recall=(tp / (tp + fn)).fillna(0),
        accuracy=(tp + tn) / n_test,
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Recalcula as metricas do Robust04 da Figura 3.")
    parser.add_argument("--auditar", action="store_true", help="Confere topicos e pares disponiveis.")
    args = parser.parse_args()

    qrels = load_qrels()
    topics = notebook_topics()
    audit_topics(qrels, topics)
    results = []
    for size in SIZES:
        pairs = load_test_pairs(size, qrels, topics)
        if not args.auditar:
            results.append(calculate_metrics(pairs, size))
    if args.auditar:
        return

    metrics = pd.concat(results, ignore_index=True)
    output = FOLDER / "resultados" / "figura3" / "figura3-robust04-metricas.parquet"
    metrics.to_parquet(output, index=False)
    print(metrics.groupby("train_size")[METRICS].mean().round(4).to_string())
    print(f"Metricas por topico: {output}")


if __name__ == "__main__":
    main()
