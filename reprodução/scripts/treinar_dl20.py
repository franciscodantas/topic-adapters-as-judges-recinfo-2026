import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import ir_datasets
import pandas as pd


FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_QUERY_ID = "1051399"
DATASETS = {
    "dl19": "msmarco-passage/trec-dl-2019/judged",
    "dl20": "msmarco-passage/trec-dl-2020/judged",
}
SEED = 159410123
EXTERNAL = FOLDER / "data" / "external"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original import train


class FixedSplitDataModule(train.RelevanceDataModule):
    reference_test_ids = None
    reference_train_counts = None
    persistent_train_workers = True

    def setup(self, stage=None):
        # Lightning calls setup again for test and predict. Keep the fit split.
        if not hasattr(self, "train_dataset"):
            super().setup(stage)
            if self.reference_test_ids is not None:
                test_ids = self.test_data["doc_id"].astype(str).tolist()
                if test_ids != self.reference_test_ids:
                    raise ValueError("A divisao de teste difere da execucao de referencia.")
                positives = int(self.train_data["relevance"].sum())
                counts = (positives, len(self.train_data) - positives)
                if counts != self.reference_train_counts:
                    raise ValueError("As contagens de treino diferem da execucao de referencia.")
                print(f"Divisao de referencia confirmada: {len(test_ids)} IDs de teste.", flush=True)

    def train_dataloader(self):
        return train.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            persistent_workers=self.persistent_train_workers and self.num_workers > 0,
        )


class EffectiveBatchMonoDecoder(train.MonoDecoderLoRA):
    accumulated_weight = None

    def training_step(self, batch, batch_idx):
        labels = batch["labels"].float()
        preds = self.forward(batch["input_ids"], batch["attention_mask"])
        weights = labels * 0.9 + 0.05
        weighted_sum = train.torch.nn.functional.mse_loss(
            preds, labels, weight=weights, reduction="sum"
        )
        batch_weight = weights.sum()
        if self.accumulated_weight is None:
            self.accumulated_weight = batch_weight
        else:
            self.accumulated_weight += batch_weight
        self.log("loss_train", weighted_sum / batch_weight, on_step=True, on_epoch=True, prog_bar=True)
        # Undo Lightning's division so gradients accumulate as weighted sums.
        return weighted_sum * self.trainer.accumulate_grad_batches

    def on_before_optimizer_step(self, optimizer):
        # The hook also runs for the last, potentially incomplete, group.
        for parameter in self.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(self.accumulated_weight)
        self.accumulated_weight = None


def load_reference(output_root, query_id, requested_size):
    candidates = list(output_root.glob(f"{query_id}-*/metrics.json"))
    if len(candidates) != 1:
        raise ValueError(f"Esperado um unico resultado de referencia para {query_id}.")
    path = candidates[0]
    baseline = json.loads(path.read_bytes())
    if any(baseline[key] != value for key, value in {
        "query_id": query_id, "seed": SEED, "requested_train_size": requested_size,
        "batch_size": 4, "accumulate_batches": 16,
    }.items()):
        raise ValueError("Configuracao da referencia incompativel com a comparacao.")
    prediction_path, = path.parent.glob("*/predictions.json")
    predictions = pd.read_json(prediction_path, lines=True, dtype={"doc_id": str})
    return baseline, predictions["doc_id"].tolist()


def topic_path(collection, query_id):
    return EXTERNAL / f"train-{collection}-{query_id}.parquet"


def prepare_topics(collection, dataset, qrels, query_ids):
    missing_topics = [
        query_id for query_id in query_ids if not topic_path(collection, query_id).is_file()
    ]
    if not missing_topics:
        return

    selected = qrels.loc[
        qrels["query_id"].isin(missing_topics), ["query_id", "doc_id", "relevance"]
    ].copy()
    if selected.duplicated(["query_id", "doc_id"]).any():
        raise ValueError("O conjunto contem julgamentos duplicados.")
    queries = {query.query_id: query.text for query in dataset.queries_iter()}
    pending_ids = set(selected["doc_id"])
    texts = {}
    print(f"Lendo o corpus para localizar as {len(pending_ids)} passagens julgadas.", flush=True)
    for doc in dataset.docs_iter():
        if doc.doc_id in pending_ids:
            texts[doc.doc_id] = doc.text
            pending_ids.remove(doc.doc_id)
            if not pending_ids:
                break
    if pending_ids:
        raise ValueError(f"{len(pending_ids)} passagens julgadas ausentes do corpus.")
    selected["query"] = selected["query_id"].map(queries)
    selected["doc"] = selected["doc_id"].map(texts)
    if selected["query"].isna().any():
        raise ValueError("O texto de uma consulta esta ausente.")
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    for query_id, topic in selected.groupby("query_id"):
        path = topic_path(collection, query_id)
        pending_path = path.with_suffix(".tmp")
        topic.to_parquet(pending_path, index=False)
        pending_path.replace(path)


def run_topic(collection, query_id, labels, requested_size, cuda_available, normalize_effective_batch):
    positive_quota = requested_size // 8
    train_positives = min(positive_quota, int(labels.gt(0).sum()))
    train_negatives = min(requested_size - positive_quota, int(labels.eq(0).sum()))
    train_count = train_positives + train_negatives
    test_count = len(labels) - train_count
    print(f"Topico {query_id}: {train_count} exemplos no treino e {test_count} no teste.", flush=True)

    output_root = FOLDER / "predicoes" / "treinos" / f"outputs_{collection}_{requested_size}"
    comparison = {}
    if normalize_effective_batch:
        baseline, test_ids = load_reference(output_root, query_id, requested_size)
        FixedSplitDataModule.reference_test_ids = test_ids
        FixedSplitDataModule.reference_train_counts = (
            baseline["train_positives"], baseline["train_negatives"]
        )
        reference_workers = baseline.get("persistent_train_workers", False)
        use_persistent_workers = reference_workers or (
            collection == "dl20" and requested_size in (192, 256)
        )
        FixedSplitDataModule.persistent_train_workers = use_persistent_workers
        train.MonoDecoderLoRA = EffectiveBatchMonoDecoder
        output_root = output_root.with_name(f"{output_root.name}_normalizacao_lote")
        comparison = {
            "loss_normalization": "effective_batch_weight_sum",
            "reference_recall": baseline["recall"],
            "reference_split_verified": True,
            "reference_persistent_train_workers": reference_workers,
            "persistent_train_workers_changed": use_persistent_workers != reference_workers,
        }
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix=f"{query_id}-", dir=output_root))
    train.RelevanceDataModule = FixedSplitDataModule
    # Use smaller batches on the GPU while keeping 64 examples per optimizer step.
    batch_size = 4 if cuda_available else 64
    accumulate_batches = 64 // batch_size
    print(f"Lote por passo: {batch_size}. Acumulacao: {accumulate_batches}.", flush=True)
    if FixedSplitDataModule.persistent_train_workers:
        print("Workers persistentes habilitados para o treino.", flush=True)
    if comparison.get("persistent_train_workers_changed"):
        print("Workers persistentes diferem da referencia deste topico.", flush=True)
    metrics, = train.main(
        encoder_type="mono",
        data_path=str(topic_path(collection, query_id)),
        query_id=query_id,
        lora=True,
        model_name="castorini/monot5-base-msmarco-10k",
        batch_size=batch_size,
        accumulate_batches=accumulate_batches,
        max_epochs=10,
        learning_rate=1e-4,
        lora_r=64,
        lora_alpha=128,
        lora_dropout=0.1,
        max_length=512,
        output_dir=str(output_dir),
        binary=True,
        predict=True,
        split=requested_size,
        seed=SEED,
    )
    results = {
        "collection": collection,
        "query_id": query_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requested_train_size": requested_size,
        "train_size": train_count,
        "train_positives": train_positives,
        "train_negatives": train_negatives,
        "test_size": test_count,
        "batch_size": batch_size,
        "accumulate_batches": accumulate_batches,
        "persistent_train_workers": FixedSplitDataModule.persistent_train_workers,
        "seed": SEED,
        **comparison,
        **metrics,
    }
    metrics_path = output_dir / "metrics.json"
    pending_path = metrics_path.with_suffix(".tmp")
    pending_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    pending_path.replace(metrics_path)
    print(f"Metricas salvas em {metrics_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Treina monoT5 com LoRA no TREC Deep Learning.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--topico", help="ID da consulta do TREC Deep Learning")
    mode.add_argument("--listar-topicos", action="store_true", help="Lista os topicos do artigo")
    mode.add_argument("--preparar-todos", action="store_true", help="Prepara os dados sem treinar")
    parser.add_argument("--tamanho", type=int, choices=[64, 128, 192, 256], default=128)
    parser.add_argument("--colecao", choices=DATASETS, default="dl20")
    parser.add_argument("--exigir-cuda", action="store_true")
    parser.add_argument("--normalizar-lote-efetivo", action="store_true")
    args = parser.parse_args()
    if os.name == "nt" and not sys.flags.utf8_mode:
        parser.error("No Windows, execute o script com a opcao python -X utf8.")

    os.chdir(FOLDER / "logs")
    dataset = ir_datasets.load(DATASETS[args.colecao])
    qrels = pd.DataFrame(dataset.qrels_iter())
    positives = qrels["relevance"].gt(0).groupby(qrels["query_id"]).sum()
    eligible_topics = positives[positives > 50].index.tolist()
    if args.listar_topicos:
        print("\n".join(eligible_topics))
    elif args.preparar_todos:
        prepare_topics(args.colecao, dataset, qrels, eligible_topics)
    else:
        query_id = args.topico or (DEFAULT_QUERY_ID if args.colecao == "dl20" else None)
        if query_id not in eligible_topics:
            parser.error(f"Informe um topico da selecao do artigo para {args.colecao.upper()}.")
        cuda_available = train.torch.cuda.is_available()
        if (args.exigir_cuda or args.normalizar_lote_efetivo) and not cuda_available:
            parser.error("CUDA indisponivel neste ambiente.")
        prepare_topics(args.colecao, dataset, qrels, [query_id])
        labels = qrels.loc[qrels["query_id"].eq(query_id), "relevance"]
        run_topic(args.colecao, query_id, labels, args.tamanho, cuda_available, args.normalizar_lote_efetivo)


if __name__ == "__main__":
    main()
