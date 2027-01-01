# Taï wildlife image classification

Classify camera trap photos from Taï National Park, Côte d'Ivoire, for the DrivenData practice competition "Conser-vision: Image Classification".

## Goals
- I am new to image data. Explain image and deep learning concepts in plain language as they come up, and say why you chose an approach.
- This is a portfolio project for employers. Keep the code clean, the README current, and results reproducible.
- Work in small steps. Propose a plan before large changes.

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
- Never commit competition data or photos, including in notebook outputs or the README. Clear image outputs before committing. Charts of our own results are fine.
- Never commit model weights or credentials.

## Sources
- Problem: https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/page/483/
- Rules: https://www.drivendata.org/competitions/87/competition-image-classification-wildlife-conservation/rules/
- Benchmark: https://blog.drivendata.org/blog/conservision-benchmark
