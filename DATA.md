# Data preparation

Install the `data` extra with `python -m pip install '.[data]'` from the project root. Prepare only the domains you plan to run. Obtain their source files under the applicable terms. All preparation commands read local files and write a new directory. They do not modify the source dataset.

Each domain has **2,048 training images and 4,096 disjoint FID reference images** at 256 × 256 RGB. The [preparation code](src/badiff/data.py) writes numbered PNGs in `train/` and `reference/`, with ordered source IDs, pixel hashes and PNG checksums in `splits.json`. Use the dataset key as the final directory name. All backbones for a dataset use the same split. Each model and dataset pair has one training run across all seven schedules.

## CelebA-HQ

Use the six training shards of [korexyz/celeba-hq-256x256](https://huggingface.co/datasets/korexyz/celeba-hq-256x256). For a fixed revision, run the following commands.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("korexyz/celeba-hq-256x256", repo_type="dataset",
                  revision="42078a1fb27b6079eaab8cf453efd3d79a8b7bda",
                  allow_patterns=["*train-*.parquet"], local_dir="raw/celeba")
PY
python -m badiff.data --dataset celeba --source raw/celeba --output data/celeba
```

The loader checks that 28,000 training rows yield 27,976 distinct RGB images. It keeps the first occurrence of each pixel hash and verifies the selected IDs and pixel hashes. The reference set is fixed before the two training blocks of 512 and 1,536 images are selected.

## LSUN Church and Bedroom

Use the complete [LSUN](https://github.com/fyu/lsun) training LMDBs. The loader accepts either the database directory itself or a parent containing the named directory. Each database must contain `data.mdb`.

```sh
python -m badiff.data --dataset church  --source raw/lsun/church_outdoor_train_lmdb --output data/church
python -m badiff.data --dataset bedroom --source raw/lsun/bedroom_train_lmdb        --output data/bedroom
```

The expected key counts are 126,227 for Church and 3,033,042 for Bedroom. Each domain uses a deterministic shuffle. The loader resizes the short side to 256 with bilinear interpolation, takes the center crop and rejects duplicates before and after cropping. It assigns the first 512 accepted images to training, the next 4,096 to the reference set and the next 1,536 to training.

## FFHQ

Use the [FFHQ release](https://github.com/NVlabs/ffhq-dataset) metadata file `ffhq-dataset-v1.json` and original aligned 1,024 × 1,024 PNG images. Put the metadata at `raw/ffhq/ffhq-dataset-v1.json` and the PNGs under `raw/ffhq/` with their five-digit names, such as `images1024x1024/00000/00000.png`. Directory nesting is arbitrary. Keep thumbnails and duplicate copies outside this tree.

```sh
python -m badiff.data --dataset ffhq --source raw/ffhq --output data/ffhq
```

The loader selects from IDs 0–59,999 for training and 60,000–69,999 for reference, in the order specified by the [split configuration](src/badiff/partitions.py). Only the selected 6,144 images are required. To inspect the IDs before preparing the originals, run `python -c 'from badiff.data import ffhq_splits; print(ffhq_splits())'`. The loader checks the metadata SHA-256 and verifies each original image against its published RGB checksum before Lanczos resizing.

## Verify the outputs

To check both partitions against the reference run, replace `celeba` with your dataset key and run

```sh
python -m badiff.data --dataset celeba --verify --output data/celeba
```

This checks the manifest and every prepared PNG. The [split configuration](src/badiff/partitions.py) specifies the CelebA-HQ selection order, FFHQ indices and initial LSUN shuffle states.

The last line of each preparation command includes the SHA-256 of `splits.json`. These values identify the reference runs. The manifest includes compressed PNG checksums, so changes in the PNG encoder can affect the digest even for unchanged pixels. For a mismatch, check the source revision, file order and decoder versions before comparing scores.

| Dataset | Reference SHA-256 of `splits.json` |
| --- | --- |
| CelebA-HQ | `ec7debcfcfd4f29f433b99cf89690ef9e0ff7b2adb2bec23994cc31c90eb38b5` |
| Church | `42c4d21f2897e8dd044173e959a77a9a45ae52e91367cb73e05fd05778f4b388` |
| Bedroom | `243e75e7a13691bd4c01304dd843177c218e8f6ecef4aafef40519d14480d0a2` |
| FFHQ | `1e3eaafce189efd15799a0a6575f7d2f5dcccedc98125814e68092439d3bcab8` |
