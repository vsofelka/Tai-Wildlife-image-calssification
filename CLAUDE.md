# Taï wildlife image classification

Classify camera trap photos from Taï National Park, Côte d'Ivoire, for the DrivenData practice competition "Conser-vision: Image Classification".

## Goals
- Learning: explain image and deep learning concepts, and the Python behind them, in plain language as they come up, and say why you chose an approach.
- Quality: lead with deep analysis, and also deliver automated tests and a demo. Keep the code clean, the README current, and results reproducible.

## How to work with me
- Propose each step and explain the concept before writing code. Work in small steps.
- When I say I want to write something myself, give hints first, then review my code.
- Run new code on a small sample before the full data.
- Record each experiment's score, including the ones that fail.

## Environment
- Local: Anaconda environment `wildlife`, Python 3.12, packages installed with pip. Run `conda activate wildlife` first, and never install into `base`. Keep `requirements.txt` up to date.
- My computer has an AMD GPU. Assume PyTorch runs on the CPU locally: use it for code, exploration and small tests only.
- Full training runs in Kaggle notebooks, so code must run in both places. Choose the device in code and do not hard-code paths.
- Do not upload competition data to Kaggle until I confirm that DrivenData allows it.

## Build phases
Finish each phase before starting the next. Current phase: 1 (environment done, PyTorch 2.16.0 CPU; data downloaded and extracted; next: the data check script). Update this line as we go.

1. Set up: download the data, create the environment, write a data check script (I write this one).
2. Explore: images per class, images per site, classes by site, sample photos, burst duplicates. End with five findings.
3. Validation split: 5 folds grouped by site, saved and never changed, with a test that no site is in both training and validation.
4. First score: simple baselines, then a fine-tuned ResNet50 at 224x224. Submit, and compare a random split with the site split.
5. Improve one thing at a time on the same fold: augmentation, better training, newer pretrained model, higher resolution, animal crops with MegaDetector (check its training sources against the rules first).
6. Finalize: average the 5 folds, calibrate probabilities, study errors by class and site, Grad-CAM heatmaps.
7. Publish: local demo, automated tests on GitHub, README case study, model card.

Full plan: https://claude.ai/artifact/Q9vSp22juDRoxVRgKvmRgN (private, so ask me for details).

## Repository layout
```
notebooks/      exploration and error analysis
src/            data, splits, model, train, predict
configs/        one settings file per experiment
tests/          data, split, submission and demo checks
app/            the demo
reports/        results table and charts
data/, models/  local only, ignored by git
```

## Task
For each test image, predict a probability for each of 8 mutually exclusive classes:
antelope_duiker, bird, blank (no animal), civet_genet, hog, leopard, monkey_prosimian, rodent.

- Metric: log loss, lower is better. Confident wrong answers cost the most.
- Submission: one row per test id, 8 probabilities summing to 1. Match the column order in `submission_format.csv`.
- Reference scores: equal odds for every class gives about 2.08. The official ResNet50 benchmark expects about 1.8.

## Data (in `data/`, never committed)
- `train_features/`, `test_features/`: .jpg images
- `train_features.csv`, `test_features.csv`: id, filepath, site
- `train_labels.csv`: one-hot labels
- `submission_format.csv`: submission template
- 16,488 training and 4,464 test images. Hog is the rarest class (978).

Check these facts against the real files when they are first loaded.

## Rules that must hold
- Validate on whole sites: no site may appear in both training and validation (for example, scikit-learn `StratifiedGroupKFold` grouped by `site`). Test sites are never seen in training, so a random split gives misleadingly good scores.
- No external data. Public pretrained models are allowed if they were not trained on the challenge data.
- Process each test image independently. Do not train on test predictions or adjust scores using other test images or test sites.
- Never commit competition data or photos, including in notebook outputs, the README, heatmaps, tests or the demo. Clear image outputs before committing. Charts of our own results are fine.
- Never commit model weights or credentials. Do not publish trained weights or host the demo online until I confirm that DrivenData allows it.
- Choose models by the held-out-site score, not the leaderboard.

## Sources
- Problem: https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/page/483/
- Rules: https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/rules/
- Official tutorial: https://blog.drivendata.org/blog/conservision-benchmark
  Use it as a worked example, with two changes: split by site instead of its random split by class, and update old code such as `pretrained=True` to the current torchvision `weights=` argument.
