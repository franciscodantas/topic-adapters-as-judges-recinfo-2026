"""Recompute the published notebook's DL20 ranking comparison with mirrored runs."""

import json
import os
import re
from pathlib import Path

import pandas as pd
from scipy.stats import t, ttest_rel

ROOT = Path(__file__).resolve().parents[2]
REPRO = Path(__file__).resolve().parents[1]
RUNS = REPRO / "data/external/dl20-passages-runs-oficiais"
OUT = REPRO / "resultados/tabelas-dl20"


def main():
    os.chdir(ROOT / "notebooks")
    notebook = json.loads(Path("eval-trecdl-llm.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    namespace = {}
    for index in range(4):
        exec(cells[index], namespace)
    manifest = json.loads((RUNS / "manifest.json").read_text(encoding="utf-8"))
    run_paths = [str(RUNS / f"input.{entry['run']}.gz") for entry in manifest]
    if len(run_paths) != 59 or len(set(run_paths)) != 59:
        raise RuntimeError("Expected 59 different DL20 runs.")
    namespace["run_paths"] = run_paths
    evaluation = re.sub(
        r"(?m)^ +pd\.concat\(\[eval\.get_(?:map|unjudged)\([^\n]*\n[^\n]*\n",
        "", cells[4]
    )
    evaluation = evaluation.replace("from tqdm.notebook import tqdm\n", "")
    evaluation = evaluation.replace("for r in tqdm(runs, desc=c):", "print(c, flush=True)\n    for r in runs:")
    qrels = namespace["qrels"]
    topics = qrels.loc[qrels["relevance"].notna(), "query_id"].unique()
    namespace["eval_topics"] = topics
    evaluation = evaluation.replace(
        'glob(f"../data/external/dl20-passages-runs/*.gz")', "run_paths"
    ).replace("depths = [5, 10, 50, 100, 1000]", """for run in runs:
    ranked = run.run_data.loc[run.run_data["query"].isin(eval_topics)]
    # trectools uses ascending doc IDs for nDCG, descending for P/R/RR.
    top_ascending = ranked.groupby("query").head(50)
    top_descending = ranked.sort_values(
        ["query", "score", "docid"], ascending=[True, False, False]
    ).groupby("query").head(50)
    run.run_data = ranked.loc[ranked.index.isin(top_ascending.index.union(top_descending.index))]
    run.run_data = run.run_data.reset_index(drop=True)
depths = [10, 50]""")
    exec(evaluation, namespace)
    scores = namespace["df"]
    # The human qrels determine the evaluated topics. Keep all available
    # system scores per topic, as in the paper's per-topic correlations.
    stats_cell = cells[14].split("\n(\n    data")[0]
    exec(stats_cell[stats_cell.index("metrics ="):], namespace)
    correlations = namespace["data"]
    alpha = namespace["df_reliability"].set_index("qrels")["alpha"]
    summary = correlations.groupby(["source", "metric"])["value"].agg(
        mean="mean", sd="std", n="count"
    ).reset_index()
    summary["ci95_half_width"] = t.ppf(0.975, summary["n"] - 1) * summary["sd"] / summary["n"]**0.5
    summary = summary[summary["metric"].isin(namespace["metrics"])].copy()
    summary["alpha"] = summary["source"].map(alpha)
    tests = []
    for metric in ["NDCG@10", "NDCG@50"]:
        by_topic = correlations[correlations["metric"].eq(metric)].pivot(
            index="query", columns="source", values="value"
        )
        for size in [64, 128, 192, 256]:
            adapter = f"relevance_adapter_{size}"
            for llm in ["relevance_qwen3_human", "relevance_gpt4o_umbrela",
                        "relevance_qwen3_few_shot_human_8", "relevance_qwen3_few_shot_umbrela_8"]:
                pairs = by_topic[[adapter, llm]].dropna()
                result = ttest_rel(pairs[adapter], pairs[llm], alternative="greater")
                tests.append({"metric": metric, "adapter": adapter, "llm": llm,
                              "n_pairs": len(pairs), "t": result.statistic, "p": result.pvalue})
    OUT.mkdir(parents=True, exist_ok=True)
    correlations.to_csv(OUT / "correlacoes-por-topico.csv", index=False)
    summary.to_csv(OUT / "tabela3.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "tabela4.csv", index=False)
    scores.drop(columns="index").astype({"system": str}).to_parquet(
        OUT / "scores.parquet", index=False
    )
    print(f"Saved results from {scores['system'].nunique()} systems in {OUT}")


if __name__ == "__main__":
    main()
