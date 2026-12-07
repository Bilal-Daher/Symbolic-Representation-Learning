## 1. Objective

This project investigates the combination of neural perception
and symbolic reasoning for solving I-RAVEN visual reasoning puzzles.

We first train neural networks to recognize visual attributes,
then use symbolic rules to identify the missing panel.

## 2. Dataset

- Dataset: I-RAVEN
- Configuration: center_single
- 300 puzzles per generated dataset
- 180 training, 60 validation and 60 test puzzles
- 8 context panels and 8 answer candidates per puzzle

Each panel contains one object described by:
- Type: 5 classes
- Size: 6 classes
- Color: 10 classes

## 3. Neural Perception

Models explored:
- Custom CNN (4×4)
- Custom CNN (8×8)
- MobileNetV3-Small
- Multi-task CNN for Type, Size and Color

The selected multi-task CNN uses an 8×8 feature representation
and a higher loss weight for Type classification.

On the test split of seed 123, this model achieved:
- Type accuracy: 99.79%
- Size accuracy: 100.00%
- Color accuracy: 99.69%
- Exact match (all three attributes): 99.48%

## 4. Symbolic Reasoning

The symbolic solver supports:
- Constant
- Progression
- Distribute_Three
- Arithmetic

Multiple compatible rules can be retained instead of
selecting the first matching rule.

## 5. Neuro-Symbolic Approaches

### Strict solver

Images -> CNN -> Argmax -> Symbolic rules -> Answer

The solver selects an answer only when exactly one candidate
satisfies the inferred constraints.

### Hybrid probabilistic solver

Images -> CNN -> Softmax -> Top-2 hypotheses
       -> Symbolic reasoning -> Candidate ranking

The hybrid system first attempts strict reasoning.

If strict reasoning fails, it explores alternative attribute
predictions, ranks candidates using log-probability scores
and accepts an answer only if the score gap is at least 2.0.

This threshold is exploratory and is not calibrated.

## 6. Experimental Results

| Dataset | Strict solver | Hybrid solver |
|---------|---------------|---------------|
| Seed 456 (test) | 56/60 (93.33%) | 59/60 (98.33%) |
| Seed 789 (test) | 57/60 (95.00%) | 59/60 (98.33%) |

Both methods produced zero incorrect answers among the
answers accepted in these experiments.

The hybrid approach recovered:
- 3 additional puzzles on seed 456
- 2 additional puzzles on seed 789

## 7. Discussion and Limitations

The results suggest that combining neural uncertainty with
symbolic constraints can recover some errors made by the CNN
without retraining the neural network.

However:
- The experiments use only the center_single configuration.
- Each panel contains a single object.
- The evaluation datasets contain only 60 test puzzles each.
- Seed 456 was used during diagnosis and threshold development.
- The Softmax outputs and score gaps are not calibrated.
- The current system can abstain when evidence is ambiguous.

These results do not establish performance on more complex
I-RAVEN configurations.
