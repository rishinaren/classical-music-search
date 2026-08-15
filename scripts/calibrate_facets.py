#!/usr/bin/env python3
"""Calibrate zero-shot facet scoring against tracks of known content.

The first verification run returned 100% confidence for every facet on every
track. That is a scoring artefact, not a model result: CLAP cosine similarities
between an audio clip and a set of RELATED text prompts sit in a narrow band
(all instrument prompts are semantically close), so a softmax at CLIP's logit
scale of 100 saturates and the top term always takes the entire mass. Under
that regime `multi_threshold` and `max_labels_per_facet` in vocab/facets.json
can never do anything, and the metadata degenerates to one label per facet.

This script measures the ACTUAL similarity distribution and sweeps temperature
so the vocabulary's thresholds are set from evidence rather than guessed.

Probe tracks are chosen by title, not by facet_hint, because facet_hint comes
from archive.org metadata keyword matching and demonstrably picks concertos
when asked for solo works.

Run:  .venv/bin/python scripts/calibrate_facets.py
"""

import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

MODEL = 'laion/larger_clap_music_and_speech'
SAMPLE_RATE = 48000
ROOT = Path(__file__).resolve().parent.parent

# Tracks whose instrumentation is unambiguous from composer + performer + title.
# 'expect' is what a correct instrumentation call looks like.
PROBES = [
    ('Bach organ (Vodrážka)', 'Prelude And Fugue In C Major, BWV 547', 'pipe organ'),
    ('Couperin organ mass', 'Messe Solemnelle', 'pipe organ'),
    ('Telemann flute/oboe/continuo', 'Sonata In D Minor For Flute, Oboe & Continuo: Largo', 'solo flute / solo oboe'),
    ('Schola Cantorum motet', 'Motet VI- Psalm 117', 'mixed choir / male voices'),
]


def as_matrix(output):
    if hasattr(output, 'pooler_output'):
        output = output.pooler_output
    return output.detach().cpu().numpy()


def normalise(m):
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-8, None)


def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = ClapModel.from_pretrained(MODEL, cache_dir=str(ROOT / '.models')).to(dev).eval()
    processor = ClapProcessor.from_pretrained(MODEL, cache_dir=str(ROOT / '.models'))

    vocab = json.loads((ROOT / 'vocab' / 'facets.json').read_text())
    facets = vocab['facets']

    index, prompts = [], []
    for fname, facet in facets.items():
        for term in facet['terms']:
            index.append((fname, term['label']))
            prompts.append(term['prompt'])

    ti = processor(text=prompts, return_tensors='pt', padding=True)
    with torch.no_grad():
        vocab_matrix = normalise(as_matrix(model.get_text_features(**{k: v.to(dev) for k, v in ti.items()})))
    print(f'vocabulary: {len(prompts)} terms, {vocab_matrix.shape[1]}-d\n')

    seed = json.loads((ROOT / 'corpus' / 'seed.json').read_text())
    by_title = {t['track_title']: t for t in seed['tracks']}

    collected = []
    for label, title, expect in PROBES:
        track = next((v for k, v in by_title.items() if title.lower() in k.lower()), None)
        if not track:
            print(f'  {label}: no matching track in seed.json, skipped')
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.mp3'
            try:
                req = urllib.request.Request(track['url'], headers={'User-Agent': 'classical-search/1.0'})
                path.write_bytes(urllib.request.urlopen(req, timeout=180).read())
                mid = max(0, int(track['duration_sec'] / 2))
                raw = subprocess.run(
                    ['ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', str(mid), '-t', '10', '-i', str(path),
                     '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1'],
                    capture_output=True, check=True).stdout
            except Exception as exc:
                print(f'  {label}: fetch/decode failed ({type(exc).__name__}), skipped')
                continue
        wave = np.frombuffer(raw, dtype=np.float32)
        try:
            ai = processor(audio=[wave], sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
        except (TypeError, ValueError):
            ai = processor(audios=[wave], sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
        with torch.no_grad():
            vec = normalise(as_matrix(model.get_audio_features(**{k: v.to(dev) for k, v in ai.items()})))[0]
        collected.append((label, expect, vocab_matrix @ vec))

    if not collected:
        print('no probes succeeded')
        return 1

    # ---- raw similarity distribution ---------------------------------------
    allsims = np.concatenate([s for _, _, s in collected])
    print('raw cosine similarity across all terms and probes:')
    print(f'  min {allsims.min():.4f}  max {allsims.max():.4f}  mean {allsims.mean():.4f}  std {allsims.std():.4f}')
    print(f'  full spread (max-min) = {allsims.max() - allsims.min():.4f}')
    print('  -> a softmax temperature T maps this spread to logit gaps of T*spread\n')

    # ---- instrumentation ranking quality ------------------------------------
    inst_rows = [i for i, (f, _) in enumerate(index) if f == 'instrumentation']
    print('instrumentation top-3 by RAW similarity (temperature-independent):')
    for label, expect, sims in collected:
        ranked = sorted(inst_rows, key=lambda i: -sims[i])[:3]
        got = ', '.join(f'{index[i][1]} ({sims[i]:.3f})' for i in ranked)
        print(f'  {label:30} expect: {expect}')
        print(f'  {"":30} got   : {got}')
    print()

    # ---- temperature sweep --------------------------------------------------
    print('temperature sweep — mean probability of the TOP instrumentation term')
    print('(1.0 == fully saturated/degenerate; ~1/37 == uniform/uninformative)')
    print(f'  uniform baseline for {len(inst_rows)} terms = {1 / len(inst_rows):.3f}\n')
    print(f'  {"T":>6} {"mean top-1 p":>13} {"mean #terms >= 0.15":>21}')
    for temp in (1, 2, 5, 10, 20, 30, 50, 100):
        tops, counts = [], []
        for _, _, sims in collected:
            s = sims[inst_rows]
            e = np.exp((s - s.max()) * temp)
            p = e / e.sum()
            tops.append(p.max())
            counts.append(int((p >= 0.15).sum()))
        print(f'  {temp:6} {np.mean(tops):13.3f} {np.mean(counts):21.1f}')

    print('\nPick the T where top-1 confidence is high enough to be a real call')
    print('but multi-select facets can still surface a genuine second label.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
