# PathologyAI

[![Tests](https://github.com/RishavGhosal/PathologyAI/actions/workflows/tests.yml/badge.svg)](https://github.com/RishavGhosal/PathologyAI/actions/workflows/tests.yml)

PathologyAI helps a human reviewer organize a batch of microscopy images. It flags images that need a clearer copy, suggests a review order, and records which suggestions the reviewer accepted or changed.

**Research and education only.** Queue position does not indicate disease risk or clinical urgency. Use de-identified examples only. Never upload identifiable patient information.

[Quick start](#quick-start) · [Try a sample](#try-a-sample) · [How priority works](#how-priority-works) · [Model guide](#model-guide) · [Code map](#code-map) · [Tests](#verification)

![PathologyAI landing page](landing-1440-viewport.png)

## Quick start

The repository includes the built React interface in [dist](dist/). For the default local demo you need **Python 3.12** and the two packages in [requirements.txt](requirements.txt). No Node.js, GPU, API key, or model weights are required.

```sh
git clone https://github.com/RishavGhosal/PathologyAI.git
cd PathologyAI
```

**Windows · PowerShell**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe app.py
```

**macOS or Linux**

```sh
python3.12 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python app.py
```

Open [localhost:8501](http://127.0.0.1:8501) if the browser does not open automatically. Set `PATHOLOGYAI_PORT` to change the port. Stop the server with Ctrl+C.

## Try a sample

1. Upload two images from [test_images/sources](test_images/sources/), such as `02_normal_skin_he.jpg` and `Air_bubble_entrapment_artifact.png`. Leave the optional models off.
2. In **Review Queue**, open an image and read the explanation for its priority. Compare the original with the overlay and heatmap. The default view shows visual variation. It cannot identify disease.
3. Confirm the suggested order or change it and add a note explaining why. Save one review and leave the second image unreviewed.
4. Download the [review CSV](#reviewed-label-research-export). Expect one reviewed row. The export excludes the other image, raw image data, filenames, and upload paths.

**Export before starting a new batch.** The server keeps the workspace in memory for the current browser session. A new batch or server restart clears the reviews.

## How priority works

The first decision is whether the image is usable. Only images that pass the blocking checks receive an earlier or later place in the review order.

```mermaid
flowchart TD
    A[Image or ZIP upload] --> B{Readable and within limits?}
    B -->|No| C[Skip and show reason]
    B -->|Yes| D{Passes image quality checks?}
    D -->|No| E[Needs Better Image]
    D -->|Yes| F{Valid experimental prediction?}
    F -->|Yes| G[Use the MHIST agreement model]
    F -->|No| H[Use the visual complexity rule]
    G --> I[Review First or Lower Priority]
    H --> I
    E --> J[Reviewer confirms or overrides]
    I --> J
    J --> K[Export reviewed rows to CSV]
```

| Label | What it means | What the reviewer can do |
| --- | --- | --- |
| **Needs Better Image** | A blocking check flagged blur, size, exposure, or a nearly blank image. | Read the reason and look for a clearer copy. Edge contact alone is advisory. |
| **Review First** | The active method placed the image earlier in the queue. | Inspect the original and check which method produced the suggestion. |
| **Lower Priority** | The active method placed the image later in the queue. | Keep it in the review workflow. It still needs human review. |

For example, a sharply focused image with strong texture can get **Review First** under the default rule. A blurry version of the same field can get **Needs Better Image** even if an experimental score is available. The quality check takes precedence.

## Model guide

The viewer and the queue answer different questions. The viewer highlights where visual features vary. The optional classifier estimates whether a tissue image resembles examples on which annotators disagreed.

```mermaid
flowchart LR
    A[Image] --> B[UNI]
    A --> C[Hibou-B]
    B --> D[Patch features]
    C --> D
    D --> E[Variation overlay]
    B --> F[1024 image features]
    F --> G[Optional MHIST classifier]
    G --> H[Review order suggestion]
```

| Configuration | What changes |
| --- | --- |
| Default | A deterministic rule uses visual variation to order usable images. |
| [Local UNI](#optional-local-uni-mode) | Adds learned features and a variation overlay. A separate optional classifier can use the UNI image vector for ordering. |
| [Local Hibou-B](#optional-local-hibou-b-mode) | Adds an alternative feature visualization. Its vectors do not feed the UNI classifier. |
| [Modal GPU](#optional-modal-gpu-mode) | Runs configured inference remotely. Review the data flow before enabling it. |

The MHIST classifier learned from **agreement among seven annotators** on colorectal polyp images. Its score is specific to that task. It has no validated interpretation for other tissues, including the skin sample above. If the classifier is unavailable, the app falls back to the deterministic rule.

## Code map

| Follow a decision | Start here |
| --- | --- |
| Browser to Python server | [React source](src/) → [HTTP routes and sessions](app.py) |
| Upload to queue | [Pipeline](pathology_ai/pipeline.py) → [Quality checks](pathology_ai/quality.py) → [Priority rules](pathology_ai/triage.py) |
| Image to model output | [UNI](pathology_ai/uni_provider.py) · [Hibou-B](pathology_ai/hibou_provider.py) · [Classifier](pathology_ai/review_model.py) |
| Review to dataset | [CSV export](pathology_ai/review_export.py) → [Grouped training data](scripts/prepare_review_training_data.py) |

## Reference

[Upload limits](#inputs-and-safeguards) · [Session state](#manual-review-and-session-state) · [Dashboards](#operational-and-model-dashboards) · [Training](#experimental-mhist-training-workflow) · [Deployment](#deploy-on-render) · [Image credits](THIRD_PARTY_NOTICES.md)


## Inputs and safeguards

- Direct uploads: PNG, JPG/JPEG, and TIFF (`.tif` or `.tiff`).
- Batch uploads: ZIP files containing supported images. Supported images in
  nested folders are read in memory; files are not extracted to disk.
- Each image is limited to 40 MB and 40 million decoded pixels.
- A complete upload batch is limited to 60 million decoded pixels so many
  individually valid images cannot exhaust application memory.
- A ZIP is limited to 100 MB compressed, 300 files, and 250 MB total
  uncompressed content. Suspicious compression ratios, unsafe paths, encrypted
  entries, system metadata, unsupported types, empty files, and unreadable or
  corrupted files are skipped with a reason.
- For a multi-page TIFF, this MVP previews and evaluates the first frame.

The Image Quality checks are conservative presentation checks, not pathology
findings. Corruption, very small dimensions, extreme darkness/brightness,
blankness, and blur are blocking failures that produce `Needs Better Image`.
Possible cropping or edge contact is an advisory only because tissue commonly
touches the edge of a microscopy field; it does not reject an otherwise usable
image.

## Model attention and local encoder limitations

The always-available attention view is a repeatable, deterministic visualization
based on edges, local contrast, and color variation. The optional local UNI mode
loads the approved pretrained pathology encoder and compares its patch-token
representations within a letterboxed 224 × 224 copy of the image. The resulting
overlay shows relative feature variation in that resized view.

UNI and Hibou-B are feature encoders, not diagnosis models or review-priority
classifiers. Hibou-B is CPU-only in this prototype and does not feed the MHIST
agreement-proxy head; that head remains UNI-specific.
When the optional local prototype head is enabled, UNI supplies a 1,024-value
embedding and the separate head suggests `Review First` or `Lower Priority`.
Otherwise those labels use the deterministic visual-complexity fallback.
`Needs Better Image` always comes from image-quality checks and overrides the
head. The UNI overlay is exploratory and must not be interpreted as a
validated clinical attention map, pathology finding, cancer prediction, or
medical conclusion. No weights are downloaded at runtime.

The included quick head was fitted to an MHIST colorectal-polyp
annotator-agreement proxy. Other tissues are out of domain. Its score is not
calibrated confidence, disease likelihood, or clinical urgency. It exists only
so the model-to-browser flow can be tested before a more carefully trained
Kaggle artifact replaces it.

The browser viewer shows the original image, feature overlay, and heatmap. The
browser's native image controls can be used to inspect a preview.

## Manual review and session state

`Review Queue` is the default tab. It sorts uploaded images by effective
reviewer priority, experimental proxy score when present, and filename.
Reviewers can filter by Awaiting/Reviewed/All and priority, choose an image,
inspect its original/overlay/heatmap views, save a review, reopen one, or save
and move to the next matching unreviewed image.

A de-identified case/slide group ID is optional for review and export, but is
required by the later grouped-training preparation workflow. Reviewer notes are
required only when the suggested priority is overridden. The bulk group action
applies the current ID to every image from the same top-level uploaded source;
it does not infer case membership from filenames, folders, or ZIP structure.

Reviewer notes, group IDs, confirmed or overridden priorities, completion time,
and reviewed status are kept in server memory for the current browser session and associated
with the image content. They are not saved to a database, written into the
source image, exported to an EMR, or shared automatically. Starting a new batch
or restarting the server removes them.

## Operational and model dashboards

`Operational Dashboard` reports queue progress, effective priority counts,
blocking image-quality findings, nonblocking advisories, reviewer agreement,
and deterministic/experimental/quality-gate/runtime-fallback provenance.

The configurable screening baseline defaults to 30 seconds per image. The
displayed **Estimated time avoided reviewing unusable images** is calculated as
`(Needs Better Image + skipped/failed inputs) × configured seconds`. It is a
user-configured estimate for unusable inputs only, not measured workflow
efficiency and not evidence that priority ranking saves time.

`Model Evaluation & Limits` displays the local feature-provider status and the
validated experimental-head metrics exposed by the server. Numeric values use
three decimal places. Missing or invalid evaluation values are never invented.

## Reviewed-label research export

Each reviewed image has an optional de-identified slide/case grouping code,
reviewer notes when needed, a confirmed/overridden priority, and completion
metadata. The export panel downloads a CSV for future review-priority model
development. It includes only reviewed images from the current batch, structured
priority and fallback provenance, stable quality codes and readable reasons,
domain declaration, proxy score, and 1,024 UNI feature columns when UNI
succeeded. Other feature encoders export their model metadata and dimension for
audit; their vectors are not placed into the fixed UNI training columns. It
excludes raw images, filenames, upload paths, and unreviewed rows.

For batches scored by the experimental head, the dashboard also bins
agreement-proxy scores by reviewer-confirmed, overridden, and awaiting-review
outcomes. This is a descriptive current-batch view, not a calibration plot or
clinical-confidence display.

The app checks group-ID length and format but cannot determine whether a value is
actually de-identified. Before download, the reviewer must confirm that notes and
group IDs contain no names, medical record numbers, dates of birth, or other
identifying information. The CSV is local and unencrypted. It is a
research/education review-order artifact, not a diagnostic dataset.

Multiple exports can be validated and prepared for Kaggle with:

```powershell
.\venv\Scripts\python.exe scripts\prepare_review_training_data.py `
  export-one.csv export-two.csv `
  --output-dir data\prepared-review-training
```

The utility removes exact duplicates, rejects conflicting image IDs, requires
valid group IDs and finite 1,024-value embeddings, and reports label/group
balance. It creates a fixed deterministic five-fold `StratifiedGroupKFold`
manifest only when both labels occur across at least five distinct groups and
every fold contains both labels with no group leakage. It never reduces the fold
count. Failure writes `validation_report.json`, exits nonzero, and leaves no
split-ready manifest or embedding artifact.

## Optional inference backends

### Optional local UNI mode

UNI is optional. Install the CPU inference packages with:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-uni.txt
```

Place the gated checkpoint at `models/uni/pytorch_model.bin`. The checkpoint is
ignored by Git and must not be redistributed. When the checkpoint and optional
packages are ready, select **Local UNI feature exploration** in the upload
settings form.
The first analysis loads the approximately 1.2 GB ViT-L checkpoint and may be
slow or use substantial memory on CPU. Select the deterministic option for the
faster fallback. Systems with a supported NVIDIA
GPU should install a matching PyTorch build using the official PyTorch selector
instead of the CPU pins in `requirements-uni.txt`.

If the local quick prototype head also exists under
`models/review_priority_head/` and `requirements-training.txt` is installed, a
the adjacent model checkbox enables its MHIST annotator-agreement proxy. The head
requires UNI and automatically falls back to the deterministic rule if it is
missing, disabled, incompatible, or fails on an image.

### Optional local Hibou-B mode

Hibou-B is an Apache-2.0 pathology feature encoder used here only for local,
exploratory feature-variation maps. Accept its Hugging Face access terms, then
place the complete `histai/hibou-b` snapshot in `models/hibou-b/` and install:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-hibou.txt
```

The snapshot and any Hugging Face token remain ignored by Git. Choose **Local
Hibou-B feature exploration (CPU)** in Model Settings after it is detected.
It is not a tissue classifier, diagnosis model, or review-priority model, and
it does not use the UNI-only MHIST proxy head. The app deliberately does not
download model weights or remote code during normal use.

### Optional Modal GPU mode

The repository includes `modal_app.py`, a separate Modal deployment target for
remote UNI and Hibou-B inference. The same endpoint can also run the optional
UNI-based MHIST review-priority head when the local
`models/review_priority_head/` artifact is present at deployment time. It uses
a Modal Volume for the gated model snapshots and a GPU-backed HTTP endpoint,
while the existing Python app keeps session state, review edits, image
rendering, and CSV export.

Install and authenticate Modal in the project environment, then deploy:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-modal.txt
.\venv\Scripts\python.exe -m modal setup
.\venv\Scripts\python.exe -m modal deploy modal_app.py
```

Before deploying, create a Modal secret named `huggingface` containing
`HF_TOKEN`. Both model repositories require gated access even though Hibou-B's
code license is Apache-2.0; UNI additionally has its CC-BY-NC-ND-4.0 research
and non-redistribution terms. The endpoint already attaches this secret during
deployment. If you want the MHIST head remotely, make sure
`models/review_priority_head/` exists locally before running `modal deploy`;
that small project artifact is copied into the Modal image and is not committed
to Git.

The endpoint uses Modal proxy authentication, so create a proxy token and
configure the app host with:

```text
PATHOLOGYAI_MODAL_URL=https://YOUR_MODAL_FUNCTION_URL
MODAL_KEY=wk-...
MODAL_SECRET=ws-...
```

On Render, add those as environment secrets. The front-end will then show
**Modal UNI GPU exploration** and **Modal Hibou-B GPU exploration** as
available. Select Modal UNI to use the remote MHIST head checkbox. If a
request fails, the backend records a deterministic fallback rather than
breaking the review workflow. All remote outputs remain exploratory feature
variation and review-order suggestions, not diagnoses.

## Optional GitHub Models captions

The region-caption service uses GitHub Models when `GITHUB_TOKEN` is set. Create
a fine-grained GitHub token with the account-level `Models: Read` permission,
then set the token in the environment where the local server runs. GitHub
Models uses an OpenAI-compatible endpoint and defaults to `openai/gpt-4.1`:

```powershell
$env:GITHUB_TOKEN = "github_pat_your_token_here"
$env:PATHOLOGYAI_CAPTION_MODEL = "openai/gpt-4.1"
python app.py
```

The token is read only by the backend and is never sent to the browser. If
`GITHUB_TOKEN` is absent, the service retains the existing `OPENAI_API_KEY`
configuration; if neither token is configured, captions use the deterministic
safe fallback.

## Experimental MHIST training workflow

MHIST can be used for a limited experiment in which seven-pathologist agreement
acts as a proxy for review difficulty. This is not a clinical priority label.
Votes of 2-5 for SSA map to `Review First`; votes of 0, 1, 6, or 7 map to
`Lower Priority`. `Needs Better Image` remains controlled only by image-quality
checks. The MHIST majority-vote disease category is retained only for auditing
and is never passed to the classifier as a feature.

With `annotations.csv` and the extracted images under `data/mhist/`, run:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\venv\Scripts\python.exe scripts\extract_uni_embeddings.py --threads 6
.\venv\Scripts\python.exe scripts\train_review_head.py --threads 6
```

The extractor resumes from committed batches in
`data/mhist/uni_embeddings.sqlite3`. The trainer fits only on MHIST's official
train partition and evaluates once on its official test partition. Local data,
embeddings, checkpoints, and trained model artifacts are ignored by Git.

The supplied MHIST annotations do not include patient/case/slide group IDs, so
patient-level leakage cannot be independently verified. Reported metrics measure
prediction of this dataset-specific agreement proxy only; they are not clinical
accuracy, diagnosis accuracy, or evidence of real-world review urgency.

The model-evaluation tab includes the seven-pathologist agreement distribution,
a compact dataset/model card, and a threshold explorer based on precomputed
held-out MHIST proxy outcomes. The explorer changes only the displayed
evaluation summary; it never changes the active model threshold or represents a
calibrated probability.

## Replacing the quick prototype head

The app can now load the fixed trusted-local artifact at
`models/review_priority_head/review_priority_head.joblib` together with its
`metadata.json` and optional `metrics.json`. These files are ignored by Git and
are never accepted through image upload. A future Kaggle-trained replacement
must keep the same 1,024-value UNI input and two review-order classes, and should
be copied with matching metadata only after its provenance, train-only model
selection, threshold, limitations, and patient/slide-level evaluation are
documented. Raw UNI magnitude or an arbitrary threshold is not a valid model.

## Deploy on Render

The repository includes a Render Blueprint in `render.yaml`. Open the Render dashboard, choose **New > Blueprint**,
connect the `RishavGhosal/PathologyAI` repository, and approve the proposed
`pathologyai` web service. Render installs the Python requirements, serves the
tracked Vite production build, checks `/healthz`, and deploys new `main`
commits after their GitHub checks pass.

The hosted service reads Render's `PORT`, binds to `0.0.0.0`, and does not try
to open a browser. Local `python app.py` behavior remains unchanged. The free
service is suitable for demonstrations, but workspace data is held in memory
and is lost when the process restarts. Do not upload protected health
information or identifiable patient data.

## Frontend development

To rebuild the bundled interface after editing [src](src/), run these commands from the repository root in PowerShell:

```powershell
npm.cmd ci
npm.cmd run build
```

Restart the Python server to serve the updated build.

## Verification

Run the frontend checks and production build, followed by the Python checks:

```powershell
npm.cmd run typecheck
npm.cmd test
npm.cmd run build
.\venv\Scripts\python.exe -m compileall -q app.py pathology_ai scripts tests
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.\venv\Scripts\python.exe -m pip check
```

Then start the app and manually confirm the viewer and review workflow with a
valid PNG/JPG, an unsupported file (directly or inside a ZIP), a corrupted
image, a blurry or very small image, a mixed valid/invalid ZIP, and a ZIP with
no supported images.

## Repository and asset notes

The repository includes a `.gitignore` that excludes the virtual environment,
Python caches, environment files, uploaded data, and model
weights. UNI weights and Hugging Face access tokens must never be committed or
redistributed.

Always inspect `git status` before committing. The included GitHub Actions
workflow type-checks and tests the React frontend, creates its production build,
then runs the Python syntax check and test suite for pushes to `main` and pull
requests. No Hugging Face token or model weight is needed by these tests.

This repository does not currently declare an open-source license. Add one only
after choosing terms that are appropriate for your own code and compatible with
all third-party assets. The separately downloaded UNI model remains governed by
its own non-commercial license and must not be placed in this repository.
Reuse information for the small test images that are safe to publish is recorded
in `THIRD_PARTY_NOTICES.md`; local images with unverified terms are ignored.
