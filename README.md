# Classical Music Search Engine

## Goal

The goal is to create a search engine for classical music. A user inputs some information about the type of music they want, and they receive a specific 20 second portion of a piece of classical music that reflects their request.

Music data exists with classical metadata, but we need something beyond this. CLAP is a multimodal model that works with text and audio, so we can compare text against the actual sound clips rather than only against what someone wrote about them.

## Data

We planned to circumvent the 5 per day Musopen cap by using the Internet Archive to pull all of the needed files. We do pull from the Internet Archive, but the cap was never the binding constraint; the data being unusable was.

`archive.org/details/musopen` is Musopen's recording project archive, not its listening library. 32 of its 34 items are multi gigabyte ZIPs of per microphone session stems, which leaves 108 usable tracks, 96% of them Chopin piano. We moved to `collection:unlockedrecordings AND subject:(classical)`, roughly 13,700 digitised LPs.

![The ingest pipeline on the canvas: track URLs stream into the custom CLAP embedding node, which fans out to the audio index and to section grouping, description and the description index.](docs/images/vscode-ingest-pipeline.png)

## Chunking and scoring

We slide the recordings themselves into chunks, run the CLAP model over each chunk, and score against a fixed set of candidate keywords. Two corrections were needed to make that scoring mean anything:

- Raw CLAP similarity is not comparable across text prompts. Some prompts sit near the centroid of the audio distribution and win against everything, so `full symphony orchestra` came back as the top instrumentation label for a solo organ recording. Subtracting a per term baseline moved top 1 accuracy from 2/4 to 4/4.
- At CLIP's usual softmax temperature of 100, the distribution saturates to a single 100% confidence label, which makes every threshold setting dead code. The temperature has to come down.

Without both corrections the facet layer is noise wearing a label.

## Sections and descriptions

We group consecutive slices that are similar into sections, and have an LLM write a short description per section. We describe chunks and sections rather than whole works so as not to over explain an entire piece with a one size description.

The description LLM never hears the audio. Its input is the archive metadata plus CLAP's inferred labels, so this layer is inference stacked on inference. Its prompt separates reliable facts from uncertain ones and bans invented detail, because otherwise it fills with confident, well retrieving fiction.

## Two layer hybrid retrieval

Layer A contains the audio fingerprints and Layer B contains the written descriptions. These are two vector indexes rather than one: a Pinecone index is fixed dimension, CLAP is 512-d and the description embeddings are 1536-d.

Fusing them requires RRF specifically, because the two layers' scores live on incomparable scales, so averaging or thresholding across them is meaningless.

![The search pipeline on the canvas: the listener request is rewritten by an LLM, embedded by the CLAP text tower, searched against both indexes, then fused and cut into a clip.](docs/images/vscode-search-pipeline.png)

## Query rewriting

On the user input, the LLM converts the query into a less vague, more concrete, term based question before the search, and then we search both layers with the rewritten query.

The rewrite has to be literate in the sound direction, not the score direction. CLAP was trained on audio captions and cannot hear "fugal exposition," "sonata form," or a Neapolitan sixth, so the rewrite prompt explicitly forbids composers, opus numbers, periods and theory terms, and pushes toward instruments, texture, tempo and character. More musical sophistication in the query makes retrieval worse.

## The 20 second clip

Layer A hits are 10 second chunks and Layer B hits are 20 to 90 second sections, so the window is chosen at fusion time from the best passage: the centre of a section, expanded around a chunk. Each result carries the recording, that window, and a timestamped URL a player seeks to.

```
query: "a solo harpsichord playing something fast and baroque"

10 excerpt(s):

1. Concerto For Harpsichord, Flute, Oboe, Clarinet, Violin And Cello: I. Allegro
   Sylvia Marlowe, Elliott Carter, Manuel De Falla, Ned Rorem, Henri Sauguet  (1965)
   clip: 1:32 – 1:52  (20s)
   matched: audio, text   score: 0.03279
   sounds like: solo harpsichord
   Solo harpsichord passage: very fast running scales and cadenza-like flourishes,
   with sudden accents and loud, thunderous moments, conveying an ecstatic,
   triumphant, heroic character.
   https://archive.org/download/lp_sonata-concerto-lovers-suite-royale_…#t=92.5,112.5

2. Concerto For Harpsichord, Flute, Oboe, Clarinet, Violin And 'Cello: 1st Mov. : Allegro
   Manuel de Falla, Julita Bermejo, Raimundo Torres, Carlos Munguía,
   Robert Veyron-Lacroix, Orquesta Nacional De España, Ataúlfo Argenta  (1957)
   clip: 0:30 – 0:50  (20s)
   matched: audio, text   score: 0.03200
   sounds like: solo harpsichord, classical guitar, solo piano
   https://archive.org/download/lp_espaavolume_manuel-de-falla-…#t=30.0,50.0
```

## RocketRide's role

RocketRide handles computations as a node or process per task, moves outputs from step to step, and turns the entire search pipeline into an HTTP endpoint that the app can actually call. The endpoint is real: `Classical search`, `state: active`, resident on the self hosted engine, one call rather than a script booting a task.

NOTE: The RocketRide Cloud chat was a lesser version of our total system. The local pipelines via the VS Code extension played a massive role for me in developing this project, and the cloud tool is ideally a deployment feature. As the cloud tool develops, it will grow in functionality to showcase my entire system.

![The retrieval leg running on RocketRide Cloud, with the source node reporting the endpoint as ready and offering its chat interface.](docs/images/cloud-pipeline-builder.png)

![The Cloud chat endpoint answering "i want music related to a solo harpsicord". This is the browsing pipeline, which searches the description layer alone and replies in prose, so it names pieces rather than returning timestamps — the excerpt output above comes from the full hybrid pipeline.](docs/images/cloud-chat-endpoint.png)

We wrote the custom audio embedding node that RocketRide does not have. Node per task and lane hand off are also what make stream and discard possible, since audio moves between `archive_audio` and `clap_embed` as an AVI stream and never as a file.

The other thing it bought is that the pipeline is a declared, checkable contract. Seven custom nodes and four pipelines, and `validate_pipelines.py` checks every `.pipe` against the live node catalog and prints the graph edge by edge, which is an independent check that the graph as described is the graph that exists.

Two qualifications:

- "Decides what runs and when" is the one claim that did not survive. Schedule is manual, and ordering, batching, resume safety, idempotency and health polling all live in `scripts/ingest.py`. RocketRide ran the graph; it did not manage the job, so it is a runner rather than a scheduler.
- The custom audio embedding node we knew we would need is exactly what excludes Cloud. There is no upload mechanism, and the remote bridge node that would have delegated GPU work back here is marked `nosaas`. Cloud runs the three stock components of Layer B; the CLAP tower and the fusion cannot leave this machine.

Net: RocketRide acts as a unified job runner platform for our infra, and it bought structure, a typed graph, and an event stream that made AI written nodes auditable, at the cost of a heavy integration tax.

## Limitations

The Cloud chat endpoint runs a reduced version of the system. Cloud cannot install custom nodes, and three of the pipeline's stages are custom:

- No audio matching. The CLAP tower stays local, so the Cloud chat searches Layer B alone.
- No fusion. Reciprocal Rank Fusion is a custom node.
- No 20 second window. The clip cutter is custom too, so Cloud returns whole sections rather than a timestamp and a link.
