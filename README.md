# AI image detector

Compare pretrained AI-image detectors on WildFC, fine-tune them, and combine their output scores with voting or trained meta-classifiers. Models run sequentially on an NVIDIA GPU. No model weights, dataset images, or experiment results are included in Git.

## 1. Install

Use Linux, Python 3.12 or 3.13, an NVIDIA driver and a CUDA-capable GPU. Run commands from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
```

All examples use physical GPU 0. Change `--gpu-index` to select a different GPU.

## 2. Download models

```sh
python scripts/fetch_detector_sources.py
python scripts/download_detector_weights.py
python scripts/download_extra_weights.py
python -m ai_detector.check_setup --extras
```

The first downloader fetches the original detectors; the second fetches NPR, Effort, SPAI, FatFormer and DRCT. It downloads official releases and extracts the six DRCT detector checkpoints. Google Drive may temporarily reject a download; retry a family, for example `python scripts/download_extra_weights.py --only effort`. The setup check reports missing checkpoints. Effort FaceForensics++ is downloaded when available but is not used for whole-image WildFC evaluation.

Sources and weights are stored under `.cache/`. To use a larger disk, link individual `.cache/detectors/<family>` directories and `.cache/clip` to directories on that disk before downloading. Fine-tuned checkpoints are stored in the selected report's `checkpoints/` directory; it can also be linked to a larger disk. Keep pretrained weights: fine-tuned checkpoints store updates on top of them.

Available configurations are Community Forensics, SAFE, UniversalFakeDetect, DDA, three AIDE checkpoints, two NPR checkpoints (`npr`, `npr_progan`), two general-image Effort checkpoints, SPAI, FatFormer, and six DRCT checkpoints. `npr_no_crop` is an inference-only 256-pixel preprocessing variant of `npr`.

## 3. Download WildFC

Request access on [Hugging Face](https://huggingface.co/datasets/pthan12/WildFC). Once approved, create a read token and enter it at the login prompt:

```sh
python scripts/login_huggingface.py
python scripts/download_wildfc.py
python scripts/extract_wildfc.py
```

Credentials are stored in `.cache/huggingface/` and data in `data/wildfc/`; both are ignored by Git. Do not share credentials.

## 4. Run WildFC

```sh
# Pretrained models: majority vote, family vote and mean scores
python scripts/run_wildfc.py --mode voting --gpu-index 0

# Pretrained models: train and evaluate all meta-classifiers
python scripts/run_wildfc.py --mode pretrained --gpu-index 0

# Fine-tune supported models, then train and evaluate all meta-classifiers
python scripts/run_wildfc.py --mode finetuned --gpu-index 0
```

The pipeline selects the original detectors and locally available additions. `--models` selects an explicit ordered list, for example:

```sh
python scripts/run_wildfc.py --mode finetuned --gpu-index 0 --models community_forensics npr spai
```

The respective output folders are `reports/pretrained_voting/`, `reports/pretrained_meta/`, and `reports/finetuned_meta/`. Open `summary.png` or `metrics.csv`; `protocol.json` records settings and feature order. Rerun the same command to resume compatible checkpoints and predictions. If model weights, inference code, or the input manifest change, use a new output folder or regenerate stale predictions. Detectors run one at a time, and stacking runs on CPU.

The pipeline uses an approximately 80/20 grouped train/test split. Fine-tuning further divides the training portion into detector training and meta-training, giving roughly 64/16/20 overall. It groups articles and exact duplicates; publishers/platforms are proxies for source diversity, not verified generator identities. Fine-tuning saves the final epoch; no test-set tuning or validation-based early stopping is used. The meta-classifiers are L2 logistic regression, linear and RBF SVM, random forest, XGBoost, and an MLP. Each uses one final score per selected detector, transformed to clipped log-odds.

### Filter weak detectors before stacking

After a fine-tuning run, select detectors that beat the majority-class accuracy baseline **on the meta-training partition**, then rerun voting and all meta-classifiers:

```sh
python -m ai_detector.classical_ensemble --manifest reports/finetuned_meta/splits/stacking_evaluation.jsonl --predictions reports/finetuned_meta/base_predictions --output reports/filtered_meta --filter-majority --models community_forensics npr spai
```

Replace the model list with the completed detectors to compare. `protocol.json` records the candidates, training-only accuracies and selected models. A fixed 0.5 score threshold is used for selection and voting.

### DRCT reconstruction prerequisite

The DRCT recipe requires reconstruction of every detector-training image, including real and fake originals. Generate them before including DRCT in a fine-tuned run:

```sh
python -m ai_detector.finetune --phase prepare
python -m pip install "diffusers>=0.35,<1"
python scripts/prepare_drct_reconstructions.py --gpu-index 0 --revision 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb
python scripts/run_wildfc.py --mode finetuned --gpu-index 0 --reconstructions data/wildfc/drct_reconstructions/manifest.jsonl
```

This downloads Stable Diffusion inpainting weights into `.cache/diffusion/` and generates images under `data/wildfc/drct_reconstructions/`. It is a substantial GPU job. Training verifies the reconstruction hashes and requires exactly the detector-training partition; stacking and test images are excluded. DRCT uses cross-entropy plus contrastive loss over a full batch, with activation-checkpointed backbone chunks.

## Training details

NPR uses its published Adam schedule for 50 epochs; SPAI uses the released multi-view setup and optimizer for 35 epochs. Effort follows the released DeepfakeBench training code. FatFormer follows the [paper's](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Forgery-aware_Adaptive_Transformer_for_Generalizable_Synthetic_Image_Detection_CVPR_2024_paper.html) 25-epoch optimizer and combined-logit objective; its trainer is reconstructed from the paper because the official repository releases inference code. DDA is an unpaired WildFC adaptation, not a full reproduction of its original paired-data recipe. WildFC and final-epoch fine-tuning differ from the authors' original training datasets and model selection. Details are saved with each training checkpoint.

For installation checks and tests:

```sh
python -m ai_detector.check_setup
python -m unittest discover -s tests -v
```
