"""TIGER: RQ-VAE movie codes and autoregressive Transformer retrieval."""
from collections import defaultdict
from collections.abc import Callable, Iterator
import math
from pathlib import Path
import sys
import time
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Code = tuple[int, ...]


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """Choose the nearest vector at each level, then quantize the residual."""
    residual = x
    quantized = torch.zeros_like(x)
    indices = []
    for codebook in codebooks:
        distances = (residual[:, None, :] - codebook[None, :, :]).square().sum(-1)
        codes = distances.argmin(dim=1)  # argmin chooses the first index on a tie.
        selected = codebook[codes]
        indices.append(codes)
        quantized = quantized + selected
        residual = residual - selected
    return torch.stack(indices, dim=1), quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Append a stable within-group index to every movie code."""
    next_index = defaultdict(int)
    semantic_ids = {}
    for item in sorted(item_codes):
        code = item_codes[item]
        semantic_ids[item] = code + (next_index[code],)
        next_index[code] += 1
    return semantic_ids


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        hidden = max(64, latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, feature_dim)
        )
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        latent = self.encoder(features)
        codes, quantized = residual_quantize(latent, self.codebooks)
        residual = latent
        quantization_loss = latent.new_zeros(())
        for level, codebook in enumerate(self.codebooks):
            selected = codebook[codes[:, level]]
            codebook_loss = F.mse_loss(selected, residual.detach())
            commitment_loss = F.mse_loss(residual, selected.detach())
            quantization_loss = quantization_loss + codebook_loss + commitment_loss
            residual = residual - selected.detach()
        # Reconstruction gradients go to the encoder; VQ losses train the books.
        straight_through = latent + (quantized - latent).detach()
        return self.decoder(straight_through), codes, quantization_loss

    @torch.no_grad()
    def initialize_codebooks(self, features: Tensor, iterations: int = 20) -> None:
        """Run k-means on encoder outputs and then on each remaining residual."""
        residual = self.encoder(features)
        entries = self.codebooks.shape[1]
        for codebook in self.codebooks:
            order = torch.randperm(len(residual), device=residual.device)
            indices = order[torch.arange(entries, device=residual.device) % len(order)]
            centers = residual[indices].clone()
            for _ in range(iterations):
                distances = (residual[:, None, :] - centers[None, :, :]).square().sum(-1)
                assignments = distances.argmin(dim=1)
                counts = torch.bincount(assignments, minlength=entries)
                totals = torch.zeros_like(centers)
                totals.index_add_(0, assignments, residual)
                occupied = counts > 0
                centers[occupied] = totals[occupied] / counts[occupied, None]
            codebook.copy_(centers)
            distances = (residual[:, None, :] - centers[None, :, :]).square().sum(-1)
            residual = residual - centers[distances.argmin(dim=1)]


def train_tokenizer(features: Tensor, latent_dim: int = 32, levels: int = 2,
                    entries: int = 32, warmup_epochs: int = 100,
                    epochs: int = 100) -> tuple[RQVAE, dict]:
    """Fit only the supplied catalog. The caller sets the random seed."""
    model = RQVAE(features.shape[1], latent_dim, levels, entries)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(warmup_epochs):
        reconstruction = model.decoder(model.encoder(features))
        loss = F.mse_loss(reconstruction, features)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.initialize_codebooks(features)
    # Start with fresh Adam moments after replacing the dictionary vectors.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for _ in range(epochs):
        reconstruction, _, quantization_loss = model(features)
        loss = F.mse_loss(reconstruction, features) + quantization_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        reconstruction, codes, quantization_loss = model(features)
        _, counts = torch.unique(codes, dim=0, return_counts=True)
        diagnostics = {
            'levels': levels,
            'entries': entries,
            'used_entries': [int(codes[:, level].unique().numel()) for level in range(levels)],
            'collision_fraction': int(counts[counts > 1].sum()) / len(features),
            'reconstruction_mse': float(F.mse_loss(reconstruction, features)),
            'quantization_loss': float(quantization_loss),
            'training_loss_first': losses[0] if losses else None,
            'training_loss_last': losses[-1] if losses else None,
        }
    return model, diagnostics


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int, *, batch_step=None, trace=None) -> list[Code]:
    """Keep the best catalog prefixes, using full-vocabulary log probabilities.

    batch_step optionally evaluates a whole beam in one Transformer call.
    trace receives the retained (code, score) pairs after every depth.
    """
    if not valid_ids or k <= 0 or beam_size <= 0:
        return []
    children = defaultdict(set)
    for code in valid_ids:
        for depth, token in enumerate(code):
            children[code[:depth]].add(token)
    beam = [((), 0.0)]
    for _ in range(len(valid_ids[0])):
        prefixes = [prefix for prefix, _ in beam]
        logits = batch_step(prefixes) if batch_step else [step(p) for p in prefixes]
        candidates = []
        for (prefix, score), row in zip(beam, logits):
            log_probs = F.log_softmax(row, dim=-1).tolist()
            for token in children[prefix]:
                candidates.append((prefix + (token,), score + log_probs[token]))
        beam = sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:beam_size]
        if trace is not None:
            trace.append(beam.copy())
    return [code for code, _ in beam[:k]]


class Seq2Seq(nn.Module):
    """Encode semantic movie codes and decode the next code token by token."""

    def __init__(self, item_codes: Tensor, vocab_sizes: list[int], config: dict):
        super().__init__()
        hidden = config['hidden']
        self.register_buffer('item_codes', item_codes)
        self.embeddings = nn.ModuleList([
            nn.Embedding(size + 2, hidden, padding_idx=0) for size in vocab_sizes
        ])
        self.source_positions = nn.Embedding(config['history_length'] + 1, hidden)
        self.target_positions = nn.Embedding(len(vocab_sizes), hidden)
        self.bos = nn.Parameter(torch.zeros(hidden))
        self.input_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(config['dropout'])
        encoder_layer = nn.TransformerEncoderLayer(
            hidden, config['heads'], hidden * 4, config['dropout'],
            activation='gelu', batch_first=True, norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            hidden, config['heads'], hidden * 4, config['dropout'],
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, config['encoder_layers'], nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, config['decoder_layers'], nn.LayerNorm(hidden),
        )
        self.outputs = nn.ModuleList([nn.Linear(hidden, size) for size in vocab_sizes])

    def encode(self, source: Tensor) -> tuple[Tensor, Tensor]:
        codes = self.item_codes[source]
        x = sum(embedding(codes[:, :, level])
                for level, embedding in enumerate(self.embeddings))
        x = x / math.sqrt(len(self.embeddings))
        positions = torch.arange(source.shape[1], device=source.device)
        x = self.dropout(self.input_norm(x + self.source_positions(positions)))
        padding = source.eq(0)
        return self.encoder(x, src_key_padding_mask=padding), padding

    def decode(self, memory: Tensor, padding: Tensor, prefix: Tensor) -> list[Tensor]:
        batch, length = prefix.shape
        inputs = [self.bos.expand(batch, -1)]
        for position in range(length):
            inputs.append(self.embeddings[position](prefix[:, position] + 1))
        x = torch.stack(inputs, dim=1)
        positions = torch.arange(length + 1, device=prefix.device)
        x = self.dropout(self.input_norm(x + self.target_positions(positions)))
        causal_mask = torch.ones(length + 1, length + 1, dtype=torch.bool,
                                 device=prefix.device).triu(1)
        hidden = self.decoder(x, memory, tgt_mask=causal_mask,
                              memory_key_padding_mask=padding)
        return [self.outputs[p](hidden[:, p]) for p in range(length + 1)]

    def forward(self, source: Tensor, targets: Tensor) -> list[Tensor]:
        memory, padding = self.encode(source)
        return self.decode(memory, padding, targets[:, :-1])


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    """Yield every nonempty training prefix with its next movie."""
    for items in histories:
        for end in range(1, len(items)):
            yield items[:end], items[end]


class TIGER:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.beam_size = 30
        self.config = dict(
            levels=2, entries=32, latent_dim=32, warmup_epochs=100,
            tokenizer_epochs=100, history_length=50, hidden=64, heads=2,
            encoder_layers=2, decoder_layers=1, dropout=0.1,
            batch_size=256, learning_rate=0.001, weight_decay=0.01,
        )
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.training_info = {}

    def _build_transformer(self) -> None:
        self.items = sorted(self.catalog)
        self.item_index = {item: index + 1 for index, item in enumerate(self.items)}
        self.source_bos = len(self.items) + 1
        self.vocab_sizes = [max(code[p] for code in self.semantic_ids.values()) + 1
                            for p in range(self.config['levels'] + 1)]
        # RQ dictionaries retain unused entries in their output vocabularies.
        self.vocab_sizes[:-1] = [self.config['entries']] * self.config['levels']
        item_codes = torch.zeros(len(self.items) + 2, len(self.vocab_sizes), dtype=torch.long)
        for item, index in self.item_index.items():
            item_codes[index] = torch.tensor(self.semantic_ids[item]) + 1
        item_codes[self.source_bos] = torch.tensor(self.vocab_sizes) + 1
        self.model = Seq2Seq(item_codes, self.vocab_sizes, self.config)

    def _source(self, history: list[int]) -> list[int]:
        recent = history[-self.config['history_length']:]
        return [self.source_bos] + [self.item_index[item] for item in recent]

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        """Fit on the supplied catalog and training histories, entirely on CPU."""
        if epochs < 0:
            raise ValueError('epochs must be nonnegative')
        torch.manual_seed(self.seed)
        self.catalog = {int(item): list(features) for item, features in catalog.items()}
        self.semantic_ids = {}
        self.item_by_id = {}
        self.training_info = dict(seed=self.seed, epochs=epochs, device='cpu', history=[])
        if not catalog:
            self.training_info['training_pairs'] = 0
            return self
        started = time.perf_counter()
        items = sorted(catalog)
        features = torch.tensor([catalog[item] for item in items], dtype=torch.float32)
        self.tokenizer, diagnostics = train_tokenizer(
            features, latent_dim=self.config['latent_dim'], levels=self.config['levels'],
            entries=self.config['entries'], warmup_epochs=self.config['warmup_epochs'],
            epochs=self.config['tokenizer_epochs'],
        )
        with torch.no_grad():
            _, codes, _ = self.tokenizer(features)
        self.semantic_ids = make_semantic_ids({item: tuple(code) for item, code in
                                               zip(items, codes.tolist())})
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        self.training_info['tokenizer'] = diagnostics
        self.training_info['tokenizer_seconds'] = time.perf_counter() - started
        self._build_transformer()
        examples = list(next_item_examples(histories))
        self.training_info['training_pairs'] = len(examples)
        width = self.config['history_length'] + 1
        sources = torch.zeros(len(examples), width, dtype=torch.long)
        targets = torch.empty(len(examples), len(self.vocab_sizes), dtype=torch.long)
        for index, (history, target) in enumerate(examples):
            source = self._source(history)
            sources[index, :len(source)] = torch.tensor(source)
            targets[index] = torch.tensor(self.semantic_ids[target])
        del examples
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config['learning_rate'],
                                      weight_decay=self.config['weight_decay'])
        for epoch in range(1, epochs + 1):
            epoch_started = time.perf_counter()
            self.model.train()
            total_loss = 0.0
            for indices in torch.randperm(len(sources)).split(self.config['batch_size']):
                if len(indices) == 0:
                    continue
                source, target = sources[indices], targets[indices]
                length = int(source.ne(0).sum(1).max())
                logits = self.model(source[:, :length], target)
                loss = sum(F.cross_entropy(row, target[:, p])
                           for p, row in enumerate(logits)) / len(logits)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += loss.item() * len(indices)
            row = dict(epoch=epoch, loss=total_loss / max(len(sources), 1),
                       seconds=time.perf_counter() - epoch_started)
            self.training_info['history'].append(row)
            print(f"Epoch {epoch}/{epochs}: loss={row['loss']:.5f}, {row['seconds']:.1f}s",
                  file=sys.stderr, flush=True)
        self.model.eval()
        self.training_info['fit_seconds'] = time.perf_counter() - started
        return self

    @torch.inference_mode()
    def recommend(self, history: list[int], k: int) -> list[int]:
        if k < 0:
            raise ValueError('k must be nonnegative')
        count = min(k, len(self.semantic_ids))
        self.last_beam_trace = []
        if count == 0:
            return []
        self.model.eval()
        source = torch.tensor([self._source(history)], dtype=torch.long)
        memory, padding = self.model.encode(source)

        def batch_step(prefixes: list[Code]) -> Tensor:
            prefix = torch.tensor(prefixes, dtype=torch.long)
            size = len(prefixes)
            return self.model.decode(memory.expand(size, -1, -1),
                                     padding.expand(size, -1), prefix)[-1]

        def step(prefix: Code) -> Tensor:
            return batch_step([prefix])[0]

        width = min(max(self.beam_size, count), len(self.semantic_ids))
        while True:
            self.last_beam_trace = []
            codes = beam_search(step, list(self.item_by_id), width, count,
                                batch_step=batch_step, trace=self.last_beam_trace)
            if len(codes) == count:
                return [self.item_by_id[code] for code in codes]
            width = min(width * 2, len(self.semantic_ids))

    def save(self, path: str | Path) -> None:
        """Store tensors and configuration without pickling the model object."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(version=1, seed=self.seed, config=self.config, catalog=self.catalog,
                        semantic_ids=self.semantic_ids, beam_size=self.beam_size,
                        training_info=self.training_info,
                        tokenizer=self.tokenizer.state_dict() if self.catalog else None,
                        model=self.model.state_dict() if self.catalog else None), path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['version'] != 1:
            raise ValueError('unsupported TIGER checkpoint version')
        result = cls(seed=data['seed'])
        for name in ('config', 'catalog', 'semantic_ids', 'beam_size', 'training_info'):
            setattr(result, name, data[name])
        result.item_by_id = {code: item for item, code in result.semantic_ids.items()}
        if not result.catalog:
            return result
        result.tokenizer = RQVAE(len(next(iter(result.catalog.values()))),
                                 result.config['latent_dim'], result.config['levels'],
                                 result.config['entries'])
        result.tokenizer.load_state_dict(data['tokenizer'])
        result.tokenizer.eval()
        result._build_transformer()
        result.model.load_state_dict(data['model'])
        result.model.eval()
        return result
