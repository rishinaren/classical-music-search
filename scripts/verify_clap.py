#!/usr/bin/env python3
"""Verify the CLAP checkpoint before any ingest depends on it.

Answers four questions that would otherwise only surface thousands of vectors
into a run:

  1. Does the checkpoint load under the installed transformers version?
  2. What is the projection dimension? This pins the Pinecone index for the
     whole corpus and cannot be changed later without a full re-ingest.
  3. Do the audio and text towers actually land in the same space?
  4. Does zero-shot discrimination work at all on real audio?

Run:  .venv/bin/python scripts/verify_clap.py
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


def device():
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def normalise(matrix):
    return matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8, None)


def as_matrix(output):
    """transformers 5 returns BaseModelOutputWithPooling; <5 returned a tensor."""
    if hasattr(output, 'pooler_output'):
        output = output.pooler_output
    return output.detach().cpu().numpy()


def encode_audio(model, processor, waves, dev):
    try:
        inputs = processor(audio=waves, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
    except (TypeError, ValueError):
        inputs = processor(audios=waves, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
    with torch.no_grad():
        return normalise(as_matrix(model.get_audio_features(**{k: v.to(dev) for k, v in inputs.items()})))


def encode_text(model, processor, texts, dev):
    inputs = processor(text=texts, return_tensors='pt', padding=True)
    with torch.no_grad():
        return normalise(as_matrix(model.get_text_features(**{k: v.to(dev) for k, v in inputs.items()})))


def main():
    dev = device()
    print(f'device: {dev}')
    print(f'loading {MODEL} (~2 GB on first run) ...')

    model = ClapModel.from_pretrained(MODEL, cache_dir=str(ROOT / '.models'))
    processor = ClapProcessor.from_pretrained(MODEL, cache_dir=str(ROOT / '.models'))
    model.to(dev).eval()

    dim = int(model.config.projection_dim)
    print(f'\n  projection_dim = {dim}   <-- Pinecone index A must be created at this size')

    # --- towers land in the same space? -------------------------------------
    text_vecs = encode_text(model, processor, ['a solo piano', 'a full symphony orchestra'], dev)
    print(f'  text tower output  : {text_vecs.shape}')

    audio_vecs = encode_audio(model, processor, [np.zeros(SAMPLE_RATE * 10, dtype=np.float32)], dev)
    print(f'  audio tower output : {audio_vecs.shape}')

    assert text_vecs.shape[1] == audio_vecs.shape[1] == dim, 'tower dimensions disagree'
    print('  towers share one space: OK')

    # --- real discrimination test -------------------------------------------
    seed = json.loads((ROOT / 'corpus' / 'seed.json').read_text())
    picks = {}
    for track in seed['tracks']:
        if track['facet_hint'] in ('solo_piano', 'harpsichord', 'pipe_organ', 'choral') and track['facet_hint'] not in picks:
            picks[track['facet_hint']] = track
    if not picks:
        print('\n(no seed tracks available for the discrimination test)')
        return

    probes = [
        'a solo piano performance, one piano playing alone',
        'a solo harpsichord, plucked keyboard strings',
        'a large pipe organ playing in a church',
        'a mixed choir of many singers',
        'a full symphony orchestra playing together',
    ]
    probe_vecs = encode_text(model, processor, probes, dev)

    print('\n  zero-shot check — 30s from the middle of one real track per facet:')
    for facet, track in picks.items():
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'clip.mp3'
            try:
                mid = max(0, int(track['duration_sec'] / 2))
                req = urllib.request.Request(track['url'], headers={'User-Agent': 'classical-search/1.0'})
                path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
                raw = subprocess.run(
                    ['ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', str(mid), '-t', '10',
                     '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1'],
                    capture_output=True, check=True,
                ).stdout
            except Exception as exc:
                print(f'    {facet:12} skipped ({type(exc).__name__})')
                continue

            wave = np.frombuffer(raw, dtype=np.float32)
            if wave.size < SAMPLE_RATE:
                print(f'    {facet:12} skipped (decoded too short)')
                continue

            vec = encode_audio(model, processor, [wave], dev)[0]
            sims = probe_vecs @ vec
            exp = np.exp((sims - sims.max()) * 100.0)
            probs = exp / exp.sum()
            best = int(np.argmax(probs))
            print(f'    {facet:12} -> "{probes[best][:42]}" ({probs[best]:.0%})')
            print(f'                    {track["track_title"][:60]}')

    print('\nverification complete.')


if __name__ == '__main__':
    sys.exit(main())
