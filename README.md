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

## 2. Download WildFC

Request access on [Hugging Face](https://huggingface.co/datasets/pthan12/WildFC). Once approved, create a read token and enter it at the login prompt:

```sh
python scripts/login_huggingface.py
python scripts/download_wildfc.py
python scripts/extract_wildfc.py
```

Credentials are stored in `.cache/huggingface/` and data in `data/wildfc/`; both are ignored by Git. Do not share credentials.

## 3. Download models

```sh
python scripts/fetch_detector_sources.py
python scripts/download_detector_weights.py
python scripts/download_extra_weights.py
python -m ai_detector.check_setup --extras
```

If a download fails, retry its family, for example `python scripts/download_extra_weights.py --only effort`. The setup check reports missing checkpoints.

Sources and weights are stored under `.cache/`. Fine-tuned checkpoints are stored in the selected report's `checkpoints/` directory. Keep the pretrained weights to load fine-tuned checkpoints.

Available configurations are Community Forensics, SAFE, UniversalFakeDetect, DDA, three AIDE checkpoints, two NPR checkpoints (`npr`, `npr_progan`), two general-image Effort checkpoints, SPAI, FatFormer, and six DRCT checkpoints. `npr_no_crop` is an inference-only 256-pixel preprocessing variant of `npr`.

## 4. Prepare DRCT reconstructions

Run this step before fine-tuning DRCT. You can skip it when using pretrained models or fine-tuning other detectors.

```sh
python scripts/prepare_wildfc.py
python -m ai_detector.finetune --phase prepare
python -m pip install "diffusers>=0.35,<1"
python -m ai_detector.reconstructions --gpu-index 0 --revision 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb
```

This downloads Stable Diffusion inpainting weights into `.cache/diffusion/` and generates images under `data/wildfc/drct_reconstructions/`. Reconstruction may take a long time.

## 5. Run WildFC

| Workflow | Data split | Output folder |
| --- | --- | --- |
| Pretrained voting | Shared 20% test set; no training | `reports/pretrained_voting/` |
| Pretrained detectors + meta-learners | 80% meta-training / 20% test | `reports/pretrained_meta/` |
| Fine-tuned detectors + meta-learners | Approximately 64% detector training / 16% meta-training / 20% test | `reports/finetuned_meta/` |

**Pretrained voting**

```sh
python scripts/run_wildfc.py --mode voting --gpu-index 0
```

**Pretrained detectors + all meta-learners**

```sh
python scripts/run_wildfc.py --mode pretrained --gpu-index 0
```

**Fine-tune detectors, then train all meta-learners**

```sh
python scripts/run_wildfc.py --mode finetuned --gpu-index 0
```

The pipeline selects the original detectors and locally available additions. `--models` selects an explicit ordered list, for example:

```sh
python scripts/run_wildfc.py --mode finetuned --gpu-index 0 --models community_forensics npr spai
```

Open `summary.png` or `metrics.csv` in the output folder. Rerun the same command to resume compatible checkpoints and predictions. Detectors run one at a time, and stacking runs on CPU.

Fine-tuning defaults to 20 epochs. The meta-classifiers are logistic regression, linear and RBF SVM, random forest, XGBoost, and an MLP.

### Filter weak detectors before stacking

After a fine-tuning run, select detectors that beat the majority-class accuracy baseline **on the meta-training partition**, then rerun voting and all meta-classifiers:

```sh
python -m ai_detector.classical_ensemble --manifest reports/finetuned_meta/splits/stacking_evaluation.jsonl --predictions reports/finetuned_meta/base_predictions --output reports/filtered_meta --filter-majority --models community_forensics npr spai
```

Replace the model list with the completed detectors to compare. `protocol.json` records the candidates, training-only accuracies and selected models. A fixed 0.5 score threshold is used for selection and voting.

Use a new output folder when changing an existing training configuration, for example `--output reports/finetuned_20_epochs`.

For installation checks and tests:

```sh
python -m ai_detector.check_setup
python -m unittest discover -s tests -v
```
