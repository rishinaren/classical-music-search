#!/usr/bin/env python3
"""Measure and correct per-term hubness bias in the facet vocabulary.

Problem this solves, measured on real corpus audio:

    Bach organ solo    -> full symphony orchestra (0.435), french horn (0.390)
    Couperin organ     -> pipe organ (0.476), organ and choir (0.459)
    Telemann winds     -> chamber orchestra (0.427), full symphony orchestra (0.423)
    Schola motet       -> mixed choir (0.565), boys choir (0.497)

'full symphony orchestra' lands in the top 3 for ALL FOUR clips, including a
solo organ recording. That is hubness: in a contrastive embedding space some
text prompts sit near the centroid of the audio distribution and therefore
score highly against everything. Raw cosine similarity is not comparable
BETWEEN terms, only between clips for a fixed term.

The correction is to measure how each term scores against a broad sample of the
corpus and subtract that baseline, leaving only the part of the score that is
specific to the clip in hand:

    calibrated(term, clip) = cos(term, clip) - mean_over_corpus(cos(term, .))

This is the standard zero-shot debiasing move, and it is cheap: one vector of
length n_terms, computed once, subtracted at scoring time.

Writes vocab/calibration.json. Re-run if the vocabulary or checkpoint changes.

Run:  .venv/bin/python scripts/build_calibration.py
"""

import argparse
import json
import random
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

# Same four known-content clips used in calibrate_facets.py, so the before/after
# comparison at the end is directly meaningful.
PROBES = [
    ('Bach organ (solo)', 'Prelude And Fugue In C Major, BWV 547', 'pipe organ'),
    ('Couperin organ mass', 'Messe Solemnelle', 'pipe organ'),
    ('Telemann flute/oboe', 'Sonata In D Minor For Flute, Oboe & Continuo: Largo', 'solo flute / oboe / woodwind'),
    ('Schola Cantorum motet', 'Motet VI- Psalm 117', 'mixed choir'),
]


def as_matrix(output):
    if hasattr(output, 'pooler_output'):
        output = output.pooler_output
    return output.detach().cpu().numpy()


def normalise(m):
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-8, None)


def encode_audio(model, processor, waves, dev):
    try:
        inputs = processor(audio=waves, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
    except (TypeError, ValueError):
        inputs = processor(audios=waves, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
    with torch.no_grad():
        return normalise(as_matrix(model.get_audio_features(**{k: v.to(dev) for k, v in inputs.items()})))


def fetch_chunks(track, per_track, rng):
    """Stream one track, return `per_track` 10s windows sampled from its interior.

    Edges are avoided: the first and last 10% of a movement are often applause,
    silence or fade, which would bias the baseline toward 'very quiet'.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'a.mp3'
        try:
            req = urllib.request.Request(track['url'], headers={'User-Agent': 'classical-search/1.0'})
            path.write_bytes(urllib.request.urlopen(req, timeout=180).read())
        except Exception:
            return []
        dur = track['duration_sec']
        lo, hi = dur * 0.1, dur * 0.9 - 10
        if hi <= lo:
            return []
        waves = []
        for _ in range(per_track):
            start = rng.uniform(lo, hi)
            try:
                raw = subprocess.run(
                    ['ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', f'{start:.2f}', '-t', '10',
                     '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1'],
                    capture_output=True, check=True).stdout
            except Exception:
                continue
            w = np.frombuffer(raw, dtype=np.float32)
            if w.size >= SAMPLE_RATE * 5:
                waves.append(w)
        return waves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', type=int, default=24, help='corpus tracks to sample')
    ap.add_argument('--per-track', type=int, default=3, help='10s windows per track')
    ap.add_argument('--seed', type=int, default=20260814)
    args = ap.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = ClapModel.from_pretrained(MODEL, cache_dir=str(ROOT / '.models')).to(dev).eval()
    processor = ClapProcessor.from_pretrained(MODEL, cache_dir=str(ROOT / '.models'))

    vocab = json.loads((ROOT / 'vocab' / 'facets.json').read_text())
    index, prompts = [], []
    for fname, facet in vocab['facets'].items():
        for term in facet['terms']:
            index.append((fname, term['label']))
            prompts.append(term['prompt'])

    ti = processor(text=prompts, return_tensors='pt', padding=True)
    with torch.no_grad():
        vocab_matrix = normalise(as_matrix(model.get_text_features(**{k: v.to(dev) for k, v in ti.items()})))

    seed = json.loads((ROOT / 'corpus' / 'seed.json').read_text())
    rng = random.Random(args.seed)

    # Spread the sample across facets so the baseline reflects the whole corpus
    # rather than the orchestral majority.
    by_facet = {}
    for t in seed['tracks']:
        by_facet.setdefault(t['facet_hint'], []).append(t)
    picks = []
    per_facet = max(1, args.tracks // max(1, len(by_facet)))
    for facet_tracks in by_facet.values():
        picks.extend(rng.sample(facet_tracks, min(per_facet, len(facet_tracks))))
    rng.shuffle(picks)
    picks = picks[: args.tracks]

    print(f'sampling {len(picks)} tracks x {args.per_track} windows for the baseline ...')
    sims = []
    for i, track in enumerate(picks, 1):
        waves = fetch_chunks(track, args.per_track, rng)
        if not waves:
            print(f'  [{i}/{len(picks)}] skip  {track["track_title"][:50]}')
            continue
        vectors = encode_audio(model, processor, waves, dev)
        for v in vectors:
            sims.append(vocab_matrix @ v)
        print(f'  [{i}/{len(picks)}] {len(waves)} windows  {track["track_title"][:50]}')

    if len(sims) < 20:
        print(f'\nonly {len(sims)} windows collected — too few for a stable baseline')
        return 1

    matrix = np.vstack(sims)  # (n_windows, n_terms)
    baseline = matrix.mean(axis=0)
    spread = matrix.std(axis=0)

    print(f'\nbaseline computed from {matrix.shape[0]} windows')
    order = np.argsort(-baseline)
    print('\n  most hub-like terms (highest baseline == score high against everything):')
    for i in order[:8]:
        print(f'    {index[i][0]:16} {index[i][1]:28} baseline {baseline[i]:+.3f}  std {spread[i]:.3f}')
    print('\n  least hub-like terms:')
    for i in order[-5:]:
        print(f'    {index[i][0]:16} {index[i][1]:28} baseline {baseline[i]:+.3f}  std {spread[i]:.3f}')

    (ROOT / 'vocab' / 'calibration.json').write_text(
        json.dumps(
            {
                '$comment': [
                    'Per-term hubness baseline: mean cosine similarity of each vocabulary',
                    'term against a facet-spread sample of corpus audio. Subtracted from raw',
                    'similarity before the per-facet softmax so terms that score highly',
                    'against everything stop dominating. Regenerate with',
                    'scripts/build_calibration.py if vocab/facets.json or the CLAP',
                    'checkpoint changes.',
                ],
                'model': MODEL,
                'windows_sampled': int(matrix.shape[0]),
                'tracks_sampled': len(picks),
                'terms': [{'facet': f, 'label': l, 'baseline': round(float(b), 6)}
                          for (f, l), b in zip(index, baseline)],
            },
            indent=2, ensure_ascii=False,
        ),
        encoding='utf-8',
    )
    print(f'\nwrote vocab/calibration.json ({len(index)} terms)')

    # ---- before/after on the known-content probes ---------------------------
    by_title = {t['track_title']: t for t in seed['tracks']}
    inst_rows = [i for i, (f, _) in enumerate(index) if f == 'instrumentation']
    print('\ninstrumentation top-3, RAW vs CALIBRATED:')
    hits_raw = hits_cal = total = 0
    for label, title, expect in PROBES:
        track = next((v for k, v in by_title.items() if title.lower() in k.lower()), None)
        if not track:
            continue
        waves = fetch_chunks({**track, 'duration_sec': track['duration_sec']}, 1, random.Random(1))
        if not waves:
            continue
        vec = encode_audio(model, processor, waves, dev)[0]
        raw = vocab_matrix @ vec
        cal = raw - baseline
        total += 1

        def top3(scores):
            return sorted(inst_rows, key=lambda i: -scores[i])[:3]

        r, c = top3(raw), top3(cal)
        expect_words = {w.strip() for w in expect.replace('/', ' ').split()}
        if expect_words & set(index[r[0]][1].split()):
            hits_raw += 1
        if expect_words & set(index[c[0]][1].split()):
            hits_cal += 1
        print(f'\n  {label}   (expect: {expect})')
        print(f'    raw : {", ".join(f"{index[i][1]} ({raw[i]:.3f})" for i in r)}')
        print(f'    cal : {", ".join(f"{index[i][1]} ({cal[i]:+.3f})" for i in c)}')

    if total:
        print(f'\n  top-1 correct — raw {hits_raw}/{total}, calibrated {hits_cal}/{total}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
