# =============================================================================
# CLAP audio/text embedding for the classical music search engine.
# =============================================================================

"""CLAP dual-tower embedding.

CLAP maps audio and text into ONE shared vector space. That is the whole reason
this project works: we embed 10-second audio chunks with the audio tower at
ingest, embed the user's text query with the text tower at search, and compare
them directly. No transcription, no captioning in between.

Two things this module produces per chunk:

  1. The raw audio vector -> Pinecone index A (Layer A retrieval).
  2. Zero-shot facet scores against vocab/facets.json -> chunk metadata.

The facet scores exist because the description LLM downstream never hears the
audio. Without them it would be inventing prose from a filename. They are also
what makes Pinecone metadata filtering possible ('only harpsichord chunks').

Chunk geometry is forced by the model: CLAP's HTSAT audio encoder consumes a
fixed ~10s window, so a chunk is 10s. The 5s hop gives 50% overlap so a musical
event landing on a boundary still sits whole inside a neighbouring chunk. The
20-second clip the user finally receives is the best adjacent PAIR of chunks.
"""

import os

from depends import depends

requirements = os.path.dirname(os.path.realpath(__file__)) + '/requirements.txt'
depends(requirements)

import json
import subprocess
from typing import Any, Dict, List

from rocketlib import debug, monitorStatus

monitorStatus('Loading CLAP')

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

monitorStatus('Loading CLAP complete')

# CLAP is trained at 48 kHz. Feeding another rate silently degrades every score.
SAMPLE_RATE = 48000


class ClapEmbedding:
    """Wraps the CLAP model plus the precomputed facet vocabulary."""

    def __init__(self, config: Dict[str, Any]):
        self._model_name = config.get('model') or 'laion/larger_clap_music_and_speech'
        self._chunk_seconds = float(config.get('chunk_seconds') or 10)
        self._hop_seconds = float(config.get('hop_seconds') or 5)
        self._cache_dir = config.get('cache_dir') or None
        self._max_labels = int(config.get('max_labels_per_facet') or 3)
        self._multi_threshold = float(config.get('multi_threshold') or 0.15)

        self._device = self._resolve_device(config.get('device') or 'auto')

        monitorStatus('Loading CLAP model', self._model_name)
        self._model = ClapModel.from_pretrained(self._model_name, cache_dir=self._cache_dir)
        self._processor = ClapProcessor.from_pretrained(self._model_name, cache_dir=self._cache_dir)
        self._model.to(self._device)
        self._model.eval()

        # The projection dimension is a property of the checkpoint, and it pins
        # the Pinecone index dimension for the entire corpus. Measure it, never
        # assume it -- the larger_clap_* checkpoints do not all match the base
        # model, and a wrong guess only surfaces as a Pinecone error thousands
        # of vectors into an ingest run.
        self._vector_size = int(self._model.config.projection_dim)

        self._temperature = float(config.get('temperature') or 20.0)

        self._facets: Dict[str, Any] = {}
        self._vocab_matrix = None  # (n_terms, dim) L2-normalised
        self._vocab_index: List[tuple] = []  # [(facet, label), ...] aligned to rows
        self._baseline = None  # (n_terms,) hubness correction, aligned to rows
        self._load_vocabulary(config.get('vocab_path'))
        self._load_calibration(config.get('calibration_path'))

        debug(f'    CLAP model        : {self._model_name}')
        debug(f'    CLAP device       : {self._device}')
        debug(f'    CLAP vector size  : {self._vector_size}')
        debug(f'    CLAP chunk/hop    : {self._chunk_seconds}s / {self._hop_seconds}s')
        debug(f'    CLAP vocab terms  : {len(self._vocab_index)}')
        monitorStatus('')

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _resolve_device(requested: str) -> str:
        """Pick a torch device, degrading gracefully rather than crashing.

        'auto' prefers Apple Silicon MPS, then CUDA, then CPU. An explicitly
        requested device that is unavailable falls back to CPU with a warning:
        a slow ingest beats a failed one.
        """
        if requested == 'auto':
            if torch.backends.mps.is_available():
                return 'mps'
            if torch.cuda.is_available():
                return 'cuda'
            return 'cpu'
        if requested == 'mps' and not torch.backends.mps.is_available():
            debug('    CLAP: mps requested but unavailable, falling back to cpu')
            return 'cpu'
        if requested == 'cuda' and not torch.cuda.is_available():
            debug('    CLAP: cuda requested but unavailable, falling back to cpu')
            return 'cpu'
        return requested

    def _load_vocabulary(self, vocab_path: str | None) -> None:
        """Embed every facet term once, at load, into a single matrix.

        Scoring a chunk is then one (1, dim) x (dim, n_terms) matmul rather than
        110 forward passes. Over ~31k chunks that is the difference between
        minutes and hours.
        """
        if not vocab_path:
            vocab_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'facets.json')
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f'CLAP facet vocabulary not found at {vocab_path}')

        with open(vocab_path, 'r', encoding='utf-8') as handle:
            vocab = json.load(handle)

        # The vocabulary file owns the scoring constants: they were tuned
        # against it, so they travel with it rather than with the pipeline config.
        scoring = vocab.get('scoring', {})
        self._multi_threshold = float(scoring.get('multi_threshold', self._multi_threshold))
        self._max_labels = int(scoring.get('max_labels_per_facet', self._max_labels))
        self._temperature = float(scoring.get('temperature', self._temperature))
        self._facets = vocab['facets']

        prompts: List[str] = []
        for facet_name, facet in self._facets.items():
            for term in facet['terms']:
                self._vocab_index.append((facet_name, term['label']))
                prompts.append(term['prompt'])

        monitorStatus('Embedding facet vocabulary', f'{len(prompts)} terms')
        self._vocab_matrix = self._encode_text(prompts)

    def _load_calibration(self, calibration_path: str | None) -> None:
        """Load the per-term hubness baseline produced by build_calibration.py.

        Without it, terms that sit near the centroid of the audio distribution
        ('full symphony orchestra', 'chamber orchestra') win almost every chunk
        regardless of content -- measured top-1 instrumentation accuracy on
        known-content clips was 2/4 raw versus 4/4 calibrated.

        Missing calibration is a warning, not an error: the node still runs,
        just with worse labels. That keeps a fresh checkout usable before the
        calibration step has been run.
        """
        if not calibration_path:
            calibration_path = os.path.join(
                os.path.dirname(os.path.realpath(__file__)), 'calibration.json'
            )
        if not os.path.exists(calibration_path):
            debug(f'    CLAP: no calibration at {calibration_path}; scoring will be hubness-biased')
            self._baseline = np.zeros(len(self._vocab_index), dtype=np.float32)
            return

        with open(calibration_path, 'r', encoding='utf-8') as handle:
            calibration = json.load(handle)

        # Match on (facet, label) rather than position: the vocabulary may have
        # been reordered or extended since the calibration was generated, and a
        # silently misaligned baseline is worse than none at all.
        lookup = {(t['facet'], t['label']): t['baseline'] for t in calibration['terms']}
        missing = [key for key in self._vocab_index if key not in lookup]
        if missing:
            debug(f'    CLAP: {len(missing)} term(s) absent from calibration, using 0.0 for those')
        self._baseline = np.array(
            [lookup.get(key, 0.0) for key in self._vocab_index], dtype=np.float32
        )

    # --------------------------------------------------------------- encoding

    @staticmethod
    def _as_matrix(output) -> np.ndarray:
        """Pull the projected embedding out of a tower's return value.

        transformers <5 returned a bare tensor from get_*_features; transformers
        5 returns BaseModelOutputWithPooling, where `pooler_output` is the
        projected vector in the shared space and `last_hidden_state` is the
        pre-projection encoder output. Taking the wrong one silently produces
        768-d text vectors that can never match 512-d audio vectors, so this is
        resolved explicitly rather than by duck-typing.
        """
        if hasattr(output, 'pooler_output'):
            output = output.pooler_output
        return output.detach().cpu().numpy()

    def _encode_text(self, texts: List[str]) -> np.ndarray:
        """Encode text through CLAP's text tower. Returns L2-normalised rows."""
        inputs = self._processor(text=texts, return_tensors='pt', padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        return self._normalise(self._as_matrix(features))

    def _encode_audio(self, waveforms: List[np.ndarray]) -> np.ndarray:
        """Encode 10s mono waveforms through CLAP's audio tower."""
        # transformers 5 renamed the processor kwarg audios -> audio and errors
        # on the old name; older versions only accept the old one.
        try:
            inputs = self._processor(
                audio=waveforms, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True
            )
        except (TypeError, ValueError):
            inputs = self._processor(
                audios=waveforms, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True
            )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self._model.get_audio_features(**inputs)
        return self._normalise(self._as_matrix(features))

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        """L2-normalise rows so a dot product is cosine similarity.

        Pinecone is queried with cosine, and normalised vectors also let the
        facet scoring below be a plain matmul.
        """
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-8, None)

    # ---------------------------------------------------------------- scoring

    def score_facets(self, audio_vector: np.ndarray) -> Dict[str, Any]:
        """Zero-shot label one chunk against the facet vocabulary.

        Similarities are softmaxed WITHIN each facet, not globally. Facets are
        independent questions -- 'which instrument' and 'how fast' should not
        compete for probability mass with each other.
        """
        # Subtract the hubness baseline so scores reflect what is specific to
        # THIS chunk rather than how popular a term is in general.
        sims = (self._vocab_matrix @ audio_vector) - self._baseline  # (n_terms,)

        labels: Dict[str, Any] = {}
        scores: Dict[str, float] = {}
        offset = 0
        for facet_name, facet in self._facets.items():
            count = len(facet['terms'])
            facet_sims = sims[offset : offset + count]
            offset += count

            # Temperature chosen by sweep (scripts/calibrate_facets.py): CLIP's
            # scale of 100 saturates to a single 100%-confidence label, making
            # multi_threshold and max_labels_per_facet dead settings. T=20 keeps
            # the top call decisive while still letting a genuine second label
            # clear the threshold.
            exp = np.exp((facet_sims - facet_sims.max()) * self._temperature)
            probs = exp / exp.sum()

            ranked = sorted(
                ((facet['terms'][i]['label'], float(probs[i])) for i in range(count)),
                key=lambda pair: -pair[1],
            )

            if facet.get('select') == 'single':
                label, prob = ranked[0]
                labels[facet_name] = label
                scores[f'{facet_name}.{label}'] = round(prob, 4)
            else:
                kept = [(lab, p) for lab, p in ranked[: self._max_labels] if p >= self._multi_threshold]
                if not kept:  # never emit an empty facet; keep the best guess
                    kept = [ranked[0]]
                labels[facet_name] = [lab for lab, _ in kept]
                for lab, p in kept:
                    scores[f'{facet_name}.{lab}'] = round(p, 4)

        return {'labels': labels, 'scores': scores}

    # ----------------------------------------------------------- audio intake

    def decode_to_pcm(self, path: str) -> np.ndarray:
        """Decode any audio file to 48 kHz mono float32 via ffmpeg.

        The corpus is mixed-format LP rips, so we do not trust the container.
        ffmpeg normalises rate, channel count and sample format in one pass.
        """
        command = [
            'ffmpeg', '-nostdin', '-loglevel', 'error',
            '-i', path,
            '-f', 'f32le', '-acodec', 'pcm_f32le',
            '-ac', '1', '-ar', str(SAMPLE_RATE),
            'pipe:1',
        ]
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f'ffmpeg failed to decode {path}: {result.stderr.decode("utf-8", "replace")[:400]}')
        return np.frombuffer(result.stdout, dtype=np.float32)

    def chunk_waveform(self, samples: np.ndarray) -> List[Dict[str, Any]]:
        """Split a decoded track into overlapping fixed-length windows."""
        window = int(self._chunk_seconds * SAMPLE_RATE)
        hop = int(self._hop_seconds * SAMPLE_RATE)
        if samples.size < window:
            # Short track: pad once rather than dropping it entirely.
            padded = np.zeros(window, dtype=np.float32)
            padded[: samples.size] = samples
            return [{'start': 0.0, 'end': samples.size / SAMPLE_RATE, 'samples': padded}]

        chunks = []
        for start in range(0, samples.size - window + 1, hop):
            chunks.append(
                {
                    'start': round(start / SAMPLE_RATE, 2),
                    'end': round((start + window) / SAMPLE_RATE, 2),
                    'samples': samples[start : start + window],
                }
            )
        return chunks

    def embed_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 16) -> List[Dict[str, Any]]:
        """Embed and facet-score every chunk of one track."""
        results = []
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            monitorStatus('CLAP embedding', f'chunk {offset + len(batch)}/{len(chunks)}')
            vectors = self._encode_audio([c['samples'] for c in batch])
            for chunk, vector in zip(batch, vectors):
                results.append(
                    {
                        'start': chunk['start'],
                        'end': chunk['end'],
                        'embedding': vector.tolist(),
                        **self.score_facets(vector),
                    }
                )
        monitorStatus('')
        return results

    def encode_query(self, text: str) -> List[float]:
        """Embed a user query with the text tower, into the audio's vector space."""
        return self._encode_text([text])[0].tolist()

    # ------------------------------------------------------------- properties

    @property
    def vector_size(self) -> int:
        return self._vector_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def chunk_seconds(self) -> float:
        return self._chunk_seconds
