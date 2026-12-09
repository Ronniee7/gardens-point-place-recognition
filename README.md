# Cross-Condition Visual Place Recognition Using Siamese ResNet18

## Project Overview

This project investigates visual place recognition under changing environmental conditions using the Gardens Point Walking Dataset.

The objective is to retrieve reference images corresponding to a query image despite differences in illumination, viewpoint, and image appearance.

## Dataset

Gardens Point Walking Dataset:

- `day_left`
- `day_right`
- `night_right`

Each traversal contains 200 images.

## Methodology

1. Load and preprocess images.
2. Extract image representations using pretrained ResNet18.
3. Calculate cosine distances for image retrieval.
4. Construct positive and negative image pairs.
5. Fine-tune ResNet18 using a Siamese network and contrastive loss.
6. Evaluate retrieval performance on held-out test images.
7. Compare pretrained and fine-tuned models.

## Model Architecture

- Backbone: ResNet18
- Feature dimension: 512
- Projection head: 512 → 256 → 128
- Embedding normalization: L2 normalization
- Loss: Contrastive loss
- Optimizer: Adam
- Learning rate: 0.0001
- Training epochs: 5

## Experimental Setup

- Training indices: 0–139
- Validation indices: 140–169
- Test indices: 170–199
- Query traversal: `night_right`
- Reference traversal: `day_left`
- Retrieval metric: Cosine distance
- Evaluation metrics: Recall@1 and Recall@5

## Results

The Siamese ResNet18 improved five of six evaluation metrics compared with pretrained ResNet18.

Its strongest improvement was Recall@5 within ±3 frames, increasing from 70.00% to 83.33%.

## Project Structure

```text
gardens-point-place-recognition/
├── data/
├── src/
├── scripts/
├── experiments/
├── results/
├── README.md
└── requirements.txt
```

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Train:

```bash
python scripts/train_siamese.py
```

Evaluate:

```bash
python scripts/compare_resnet_models.py
```

Generate figures and CSV results:

```bash
python scripts/generate_final_artifacts.py
```

## Limitations

- The held-out test set contains only 30 queries.
- Exact frame retrieval remains challenging.
- Validation loss indicates possible overfitting.
- The experiment evaluates one cross-condition traversal pair.

## Future Work

- Evaluate day-to-day viewpoint variation.
- Investigate data augmentation and regularization.
- Increase the evaluation sample size.
- Explore more robust feature representations.