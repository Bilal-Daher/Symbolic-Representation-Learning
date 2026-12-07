
# Multi-Attribute Classification — I-RAVEN

## Objective

Predict three symbolic attributes simultaneously:
- Type: 5 classes
- Size: 6 classes
- Color: 10 classes

Dataset: I-RAVEN, center_single configuration.

Training setup:
- 300 generated puzzles, seed 42
- 2,880 training images
- 960 validation images
- Image resolution: 160 × 160
- Optimizer: Adam, learning rate 0.001
- Batch size: 32
- Maximum epochs: 20
- Best checkpoint selected by validation loss

## Validation results (seed 42)

| Model | Type | Size | Color | Exact Match |
|---|---:|---:|---:|---:|
| CNN 4x4, Type x1 | 87.71% | 99.79% | 99.38% | 86.88% |
| CNN 4x4, Type x2 | 93.23% | 99.79% | 98.75% | 92.08% |
| CNN 8x8, Type x1 | 98.96% | 100.00% | 99.69% | 98.65% |
| CNN 8x8, Type x2 | 99.90% | 100.00% | 99.90% | 99.79% |

## Evaluation on newly generated data (seed 123)

No additional training was performed.

| Model | Type | Size | Color | Exact Match |
|---|---:|---:|---:|---:|
| CNN 8x8, Type x1 | 99.17% | 100.00% | 99.27% | 98.44% |
| CNN 8x8, Type x2 | 99.79% | 100.00% | 99.69% | 99.48% |

## Observations

Increasing the spatial feature representation from 4x4 to 8x8
improved validation performance in these experiments.

Increasing the Type loss weight from 1 to 2 also improved
Exact Match accuracy in the observed runs.

The CNN 8x8 with Type weight 2 achieved the highest
Exact Match on both evaluated datasets.

## Limitations

Results are based on the center_single configuration.
All models were evaluated using data from the same generator.

The seed 123 evaluation set has been reused for model
comparison, so an additional untouched test set would
be preferable for final reporting.

Experiments were performed with a single training seed.
Repeated runs are needed to measure variability.

## Next steps

- Evaluate additional random seeds.
- Extend attribute prediction to Angle.
- Explore more complex I-RAVEN configurations.
- Implement symbolic rule reasoning.

