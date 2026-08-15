# Engineering notes

Everything here was found by running the pipeline, not by reading docs. Most of
it failed *after* a track had already been fetched and embedded. Kept out of the
README so that stays a description of the system; kept at all because every
entry cost real time to find and each one is silent in its own way.

## Two patches to the installed engine

Applied to `~/Library/Application Support/RocketRide/engine`. Both are backed up
as `*.orig` next to the originals, and **an engine upgrade will revert them**.

| File | Why |
| --- | --- |
| `nodes/pinecone/IGlobal.py` | pinecone-client ≥ 7 returns `IndexModel` objects from `list_indexes()`, but the code calls `.get()` on them. Creation succeeds on a fresh account; every later run then dies with `'IndexModel' object has no attribute 'get'`. The same warning is emitted by RocketRide Cloud, at `/opt/rocketride/nodes/pinecone/IGlobal.py:226`, where it cannot be patched. |
| `nodes/pinecone/pinecone.py` | Pinecone rejects the whole upsert on any null metadata value. `DocMetadata` defaults `signature` to `None`, and the control document built in `ai/common/store.py` never sets it — so on a brand-new index the control document could never be written, surfacing later as the misleading `Collection does not have control document, found 0`. |

## Gotchas that shaped the code

- **Provider name is the `protocol`, not the directory.** `nodes/store_pinecone/`
  declares `pinecone://` and the engine serves it as `pinecone`. The docs example
  showing `"provider": "store_pinecone"` fails with *service not found*.
- **`preconfig` is mandatory**, despite manifest comments calling it optional.
  Without it: `<service> does not have a preconfig section`.
- **With `"profile"` set, only the object named after the profile is read.**
  `Config.getNodeConfig` does `userConfig = connConfig.get(profile, {})` — every
  top-level key beside `profile` is discarded. Without `"profile"`, the reverse:
  top-level keys are used and a nested object is overlaid *underneath* them. The
  profile is also the **whitelist**: a key absent from `preconfig.profiles[p]`
  never arrives, so every key a node reads must be declared there even with no
  useful default. Upstream: rocketride-server#1839.
- **A node cannot read the task environment.** The engine expands
  `${ROCKETRIDE_*}` in a *component's config* from the env the client forwarded
  with the execute request, but that env is not in the node's `os.environ`, and
  `rocketlib.expand('%NAME%')` does not reach it either. A node that forwards a
  whole `.pipe` elsewhere must therefore take credentials through its own config
  fields. An unexpanded placeholder is not an error — the literal
  `${ROCKETRIDE_PINECONE_KEY}` travels to the remote engine and returns
  `[401] Invalid API key`, which reads as a credentials problem.
- **`ai.common.avi.descriptor` does not exist in released engines** (3.3.1 ships
  `avi/` with audio, frame and reader only). `archive_audio` and `clap_embed`
  pass track metadata as their own JSON header on the AVI `BEGIN` payload.
- **`send()` auto-detects mimetype.** A JSON string is detected as
  `application/json` and routed to the webhook's `json` lane — `archive_audio`
  listens on `text`, so payloads were accepted, counted completed, and silently
  dropped. Force `mimetype='text/plain'`.
- **`Question.addInstruction(title, instruction)` takes two arguments.** Passing
  one raises, and `describe_section` fell back to label dumps for every section.
- **`QuestionText` forbids extra fields** — stashing the original query on it
  kills the search.
- **`Doc.embedding` is annotated `List[float]`** — an explicit `None` fails
  pydantic validation, while leaving the field unset is fine.
- **`DocMetadata` extras live in `model_extra`, not `dir()`.** Iterating `dir()`
  finds nothing and leaves every section unlabelled.
- **One write per objectId.** Vector stores here delete an objectId's existing
  chunks before writing new ones, so batched flushes delete each other. A
  153-chunk track flushed at 64/128/153 stored exactly 25 vectors. `clap_embed`
  now writes each track once.
- **Object *name* determines objectId, and stores replace by objectId.** The
  engine derives a deterministic UUID5 from the name, so naming sends by
  position (`batch-0000.txt`) makes every run overwrite the previous run's data
  — a 153-vector track was silently replaced by an 8-vector one.
  `scripts/ingest.py` names each send from a hash of its track URLs.
- **`is_section`, not `embedding_model`, identifies the retrieval layer.**
  Pinecone does not return `embedding_model` on search hits, so RRF saw one
  undifferentiated list and fusion silently stopped fusing.
- **A task outlives its client.** Disconnecting does not stop it; a live task
  makes `use()` fail with *Pipeline is already running*. `get_task_token` needs
  `(project_id, source)` — two arguments — so a `.pipe` without a `project_id`
  leaves a task that cannot be found and terminated.
- **`get_task_status()` returns a dict on some paths and a pydantic object on
  others.** Handling one shape reported `state=None completed=0` while the
  ingest was demonstrably running.
- **First run against a missing index fails.** RocketRide writes the control
  document only during index creation, so a created-but-empty index can never
  self-heal — delete it and re-run.
- **`--autoterm` kills a standalone engine**, since it exits when stdin closes.
  `run_engine.sh` omits it; the extension needs it.
- **Node warnings are invisible in the engine's stdout.** That log carries only
  the web server's access lines. `debug()`/`warning()` arrive as DAP events — a
  node that swallows its own failure looks exactly like one that found nothing.
  `scripts/trace_search.py` subscribes and prints them.
- **The `prompt` node answers twice.** It collects its inputs and emits one
  merged, instructed question when the object closes, but never suppresses the
  framework's default forwarding, so the *original* question reaches the LLM as
  well. `examples/rag-pipeline.pipe` upstream has the same shape.
- **Cloud does not implement the deploy API.** `deploy.add` against
  `api.rocketride.ai` returns `Invalid command: rrext_deploy_add`; so does
  `rrext_deploy_list`.

## Known limits

- **CLAP hears sound, not scores.** Instrumentation and texture are reliable;
  "fugal exposition" or "Neapolitan sixth" are not audible and are deliberately
  absent from the vocabulary.
- **Mood is the weakest facet** — it flips between adjacent overlapping chunks.
  Section grouping smooths it, but do not trust a single chunk's mood label.
- **The calibration baseline is small** (39 windows / 13 tracks). Rerun
  `build_calibration.py --tracks 60` before a full ingest for a steadier one.
- **Two Pinecone indexes are required** — an index is fixed-dimension and the
  layers are 512-d and 1536-d.
- **`clap_embed`'s per-component settings are dead**, via the profile rule
  above. Nothing is wrong with the indexed data: `vocab_path` and
  `calibration_path` fall back to symlinks pointing at `vocab/`, and `device`
  falls back to `auto`, which picks MPS anyway. The only real divergence is
  `cache_dir` — the checkpoint sits in `~/.cache/huggingface`, not `./.models`.
  Fixing it means nesting the keys under `"music_speech"` *and* adding them to
  every profile in `clap_embed/services.json`; do it with an absolute
  `ROCKETRIDE_CLAP_CACHE`, or the 1.7 GB checkpoint re-downloads into the
  engine's own directory.
