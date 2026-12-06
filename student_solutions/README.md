# Student Solutions Directory

This directory is where **your code** should go!

## 📁 Recommended Structure

```
student_solutions/
├── models/              # Your model implementations
├── training/            # Training scripts
├── evaluation/          # Evaluation scripts
├── utils/               # Helper functions
└── checkpoints/         # Saved model checkpoints (not in git)
```

## 🚀 Getting Started

### 1. Create your model

Create a file in `models/` for your model architecture:

```python
# models/my_model.py
import torch
import torch.nn as nn

class RAVENSolver(nn.Module):
    def __init__(self):
        super().__init__()
        # Your architecture here
        
    def forward(self, x):
        # Your forward pass
        return x
```

### 2. Create a data loader

Create utilities to load the RAVEN data:

```python
# utils/data_loader.py
import numpy as np
from torch.utils.data import Dataset

class RAVENDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        # Load your data
        pass
        
    def __getitem__(self, idx):
        # Return one sample
        pass
        
    def __len__(self):
        # Return dataset size
        pass
```

### 3. Create a training script

```python
# training/train.py
import torch
from torch.utils.data import DataLoader

# Your training loop here
```

### 4. Create an evaluation script

```python
# evaluation/evaluate.py
import numpy as np

# Your evaluation metrics here
```

## 💡 Tips

- Keep your code modular and well-documented
- Use meaningful variable and function names
- Add comments to explain complex logic
- Test each component independently
- Use version control (git) to track your progress

## 📊 Example Workflow

1. **Data Loading**: Load `.npz` files from `../data/`
2. **Preprocessing**: Convert images to tensors, normalize, etc.
3. **Model Training**: Train your model on the training set
4. **Validation**: Evaluate on validation set during training
5. **Testing**: Final evaluation on test set
6. **Analysis**: Analyze errors and visualize results

## 🔧 Useful Code Snippets

### Loading a RAVEN problem

```python
import numpy as np

# Load one problem
data = np.load('../data/test-1k/center_single/RAVEN_0_train.npz')

images = data['image']           # (16, 160, 160)
target = data['target']          # scalar (0-7)
meta_matrix = data['meta_matrix'] # (12, 9)
```

### Visualizing a matrix

```python
import matplotlib.pyplot as plt

def show_raven_matrix(images):
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for i in range(8):
        row, col = divmod(i, 3)
        axes[row, col].imshow(images[i], cmap='gray')
        axes[row, col].axis('off')
    axes[2, 2].axis('off')  # Bottom-right is empty
    plt.tight_layout()
    plt.show()
```

## 📝 Documentation

Document your approach in a notebook or markdown file:
- What architecture did you choose and why?
- What hyperparameters did you use?
- What were your results?
- What challenges did you face?
- What would you improve?

Good luck! 🚀

