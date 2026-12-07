"""Evaluate a fitted or checkpoint-backed recommender on validation by default."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
from time import perf_counter
from typing import Protocol, Self

Catalog = dict[int, list[float]]
Examples = list[tuple[list[int], int]]


class Recommender(Protocol):
    def recommend(self, history: list[int], k: int) -> list[int]: ...


class Popularity:
    """Count train interactions, including repeats; break ties by numeric ID."""
    def fit(self, catalog: Catalog, histories: list[list[int]], epochs: int = 1) -> Self:
        counts = Counter(item for history in histories for item in history)
        self.ranked = sorted(catalog, key=lambda item: (-counts[item], item))
        return self

    def recommend(self, history: list[int], k: int) -> list[int]:
        return self.ranked[:k]


def load_data(directory: Path, splits: tuple[str, ...]) -> tuple[Catalog, list[list[int]], dict[str, Examples]]:
    def read(name: str):
        with (directory / f'{name}.json').open(encoding='utf-8') as stream:
            return json.load(stream)

    catalog = {int(item): features for item, features in read('catalog').items()}
    histories = list(read('train').values())

    def split(name: str) -> Examples:
        return [(history, target) for history, target in read(name)]

    return catalog, histories, {name: split(name) for name in splits}


def evaluate(model: Recommender, examples: Examples, catalog: Catalog | None = None) -> dict[str, float]:
    hits_by_rank = Counter()
    for query, (history, target) in enumerate(examples, start=1):
        ranked = model.recommend(history, k=10)
        if (not isinstance(ranked, list) or len(ranked) > 10
                or any(type(item) is not int for item in ranked)
                or len(set(ranked)) != len(ranked)):
            raise ValueError(f'query {query}: recommend must return a list of up to 10 distinct integer IDs')
        if catalog is not None and (len(ranked) != min(10, len(catalog))
                                    or any(item not in catalog for item in ranked)):
            raise ValueError(f'query {query}: recommend must return min(10, catalog size) catalog IDs')
        if target in ranked:
            hits_by_rank[1 + ranked.index(target)] += 1
    count = len(examples) or 1  # Empty splits report zeros.
    scores = {}
    for k in (5, 10):
        ranks = range(1, k + 1)
        scores[f'Recall@{k}'] = sum(hits_by_rank[r] for r in ranks) / count
        scores[f'NDCG@{k}'] = math.fsum(hits_by_rank[r] / math.log2(r + 1) for r in ranks) / count
    return scores


def diagnose_query(model, history: list[int], target: int, baseline: Recommender) -> dict:
    """Compare one ranking and follow the target code through the TIGER beam."""
    tiger_top10 = model.recommend(history, 10)
    bert_top10 = baseline.recommend(history, 10)
    target_code = model.semantic_ids[target]
    trace = []
    retained = True
    last_survived_depth = 0
    for depth, beam in enumerate(model.last_beam_trace, start=1):
        prefix = target_code[:depth]
        position = next((index for index, (code, _) in enumerate(beam) if code == prefix), None)
        retained = retained and position is not None
        if retained:
            last_survived_depth = depth
        trace.append({
            'depth': depth,
            'prefix': list(prefix),
            'retained': retained,
            'beam_rank': position + 1 if retained else None,
            'score': float(beam[position][1]) if retained else None,
            'worst_retained_score': float(beam[-1][1]) if beam else None,
        })
    return {
        'history_last_10': history[-10:],
        'history_length': len(history),
        'target': target,
        'target_semantic_id': list(target_code),
        'tiger_top10': tiger_top10,
        'bert4rec_top10': bert_top10,
        'tiger_rank': tiger_top10.index(target) + 1 if target in tiger_top10 else None,
        'bert_rank': bert_top10.index(target) + 1 if target in bert_top10 else None,
        'beam_size': model.beam_size,
        'beam_trace': trace,
        'last_survived_depth': last_survived_depth,
        'reached_full_code': last_survived_depth == len(target_code),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='baseline')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--beam-size', type=int, help='Override the TIGER search width.')
    parser.add_argument('--history-length', type=int, help='Maximum history length for TIGER training.')
    parser.add_argument('--save', type=Path, help='Save the fitted TIGER checkpoint.')
    parser.add_argument('--load', type=Path, help='Load TIGER without fitting it again.')
    parser.add_argument('--output', type=Path, help='Save the metrics JSON.')
    parser.add_argument('--record', type=Path, help='Save parameters, timings and metrics as JSON.')
    parser.add_argument('--query-index', type=int, help='Inspect one query by its zero-based index.')
    parser.add_argument('--query-output', type=Path, help='Save the query comparison and beam trace.')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.beam_size is not None and args.beam_size < 1:
        parser.error('--beam-size must be positive')
    if args.history_length is not None and (args.history_length < 1 or args.load is not None):
        parser.error('--history-length must be positive and is available only when training')
    tiger_options = (args.load, args.save, args.beam_size, args.history_length)
    if args.model != 'tiger' and any(value is not None for value in tiger_options):
        parser.error('--load, --save, --beam-size and --history-length are available only for TIGER')
    if (args.query_index is None) != (args.query_output is None):
        parser.error('--query-index and --query-output must be used together')
    if args.query_index is not None:
        if args.model != 'tiger' or args.split == 'both':
            parser.error('query inspection requires --model tiger and --split val or test')
        if args.query_index < 0:
            parser.error('--query-index must be nonnegative')

    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    catalog, histories, queries = load_data(args.data_dir, splits)
    if args.query_index is not None and args.query_index >= len(queries[args.split]):
        parser.error('--query-index is outside the selected split')
    torch_version = None
    if args.model in ('tiger', 'bert4rec'):
        import torch
        torch.set_num_threads(args.threads)
        torch_version = str(torch.__version__)

    model: Recommender
    fit_seconds = None
    try:
        if args.model == 'bert4rec':
            from seq_baselines import load_baseline
            model = load_baseline(args.model, args.checkpoint_dir, catalog)
        elif args.model == 'tiger':
            from submission import TIGER
            if args.load is not None:
                model = TIGER.load(args.load)
                if model.catalog != catalog:
                    raise ValueError('the TIGER checkpoint and input catalog differ')
            else:
                model = TIGER(seed=args.seed)
                if args.history_length is not None:
                    model.config['history_length'] = args.history_length
                started = perf_counter()
                model.fit(catalog, histories, epochs=args.epochs)
                fit_seconds = perf_counter() - started
            if args.beam_size is not None:
                model.beam_size = args.beam_size
            if args.save is not None:
                args.save.parent.mkdir(parents=True, exist_ok=True)
                model.save(args.save)
        else:
            started = perf_counter()
            model = Popularity().fit(catalog, histories)
            fit_seconds = perf_counter() - started

        scores = {}
        evaluation_seconds = {}
        for name, examples in queries.items():
            started = perf_counter()
            scores[name] = evaluate(model, examples, catalog)
            evaluation_seconds[name] = perf_counter() - started

        if args.query_index is not None:
            from seq_baselines import load_baseline
            baseline = load_baseline('bert4rec', args.checkpoint_dir, catalog)
            history, target = queries[args.split][args.query_index]
            query_record = {'split': args.split, 'index': args.query_index,
                            **diagnose_query(model, history, target, baseline)}
    except NotImplementedError as exc:
        parser.exit(2, f'{args.model} is unfinished: {exc}\n')
    except ValueError as exc:
        parser.error(str(exc))

    metrics_json = json.dumps(scores, indent=2, allow_nan=False) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(metrics_json, encoding='utf-8')
    if args.record is not None:
        config = getattr(model, 'config', {})
        training_info = getattr(model, 'training_info', {})
        epochs = None
        if args.model == 'tiger':
            epochs = training_info.get('epochs', config.get('epochs')) if args.load else args.epochs
        record = {
            'model': args.model,
            'split': args.split,
            'seed': getattr(model, 'seed', args.seed) if args.model == 'tiger' else None,
            'epochs': epochs,
            'beam_size': getattr(model, 'beam_size', None),
            'loaded_checkpoint': str(args.load) if args.load is not None else None,
            'catalog_size': len(catalog),
            'query_counts': {name: len(examples) for name, examples in queries.items()},
            'fit_seconds': fit_seconds,
            'evaluation_seconds': evaluation_seconds,
            'environment': {
                'python': platform.python_version(),
                'torch': torch_version,
                'device': 'cpu',
                'threads': args.threads if torch_version is not None else None,
            },
            'config': config,
            'training_info': training_info,
            'scores': scores,
        }
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.query_output is not None:
        args.query_output.parent.mkdir(parents=True, exist_ok=True)
        args.query_output.write_text(json.dumps(query_record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(metrics_json, end='')


if __name__ == '__main__':
    main()
