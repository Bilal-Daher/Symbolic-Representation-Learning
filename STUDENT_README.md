# RAVEN-I Symbolic Representation Learning - Student Project

Welcome to the RAVEN-I Symbolic Representation Learning project! This repository contains everything you need to get started with learning symbolic representations from abstract visual reasoning tasks.

## 📋 Project Overview

This project challenges you to develop machine learning algorithms that can:
- **Input**: Images of RAVEN-I matrices (abstract visual reasoning puzzles)
- **Output**: Symbolic representations (rules and attributes)
- **Goal**: Learn to extract abstract reasoning patterns from visual data

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd A-I-RAVEN-datasets
```

### 2. Set Up Your Environment

```bash
# Create a virtual environment
python3.9 -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate     # On Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Generate Your First Dataset

```bash
cd I-RAVEN

# Generate a small test dataset (1000 samples)
python main.py --save-dir ../data/test-1k --seed 42 --num-samples 1000
```

This will create a `data/test-1k/` directory with `.npz` and `.xml` files organized by spatial configuration.

### 4. Explore the Data

Check out the provided notebooks in the `notebooks/` directory:
- `exploration_template.ipynb` - Template for data exploration
- `visualization_examples.ipynb` - Examples of how to visualize RAVEN matrices

## 📁 Repository Structure

```
.
├── I-RAVEN/                    # Core dataset generation code
│   ├── main.py                 # Main generation script
│   ├── rendering.py            # Image rendering functions
│   ├── serialize.py            # Symbolic representation serialization
│   ├── api.py                  # Utility functions
│   └── ...                     # Other core modules
├── notebooks/                  # Jupyter notebooks for exploration
│   ├── exploration_template.ipynb
│   └── visualization_examples.ipynb
├── student_solutions/          # Your code goes here!
│   ├── models/                 # Your model implementations
│   ├── training/               # Training scripts
│   ├── evaluation/             # Evaluation scripts
│   └── utils/                  # Helper functions
├── data/                       # Generated datasets (not in git)
├── TODO.md                     # Project tasks (French)
├── TODO_ENGL.md                # Project tasks (English)
├── README.md                   # Original repository README
├── STUDENT_README.md           # This file
└── requirements.txt            # Python dependencies
```

## 📚 Documentation

- **[TODO_ENGL.md](TODO_ENGL.md)** - Complete project guide with all tasks and phases
- **[TODO.md](TODO.md)** - Version française du guide de projet
- **[README.md](README.md)** - Original repository documentation

## 🎯 Your Tasks

Follow the detailed instructions in [TODO_ENGL.md](TODO_ENGL.md). Here's a quick overview:

### Phase 1: Data Generation ✅
- Set up your environment
- Generate test and full datasets
- Understand the data formats

### Phase 2: Data Exploration 🔍
- Load and visualize RAVEN matrices
- Analyze symbolic representations
- Compute dataset statistics

### Phase 3: Model Development 🧠
- Implement your learning algorithms
- Choose your approach (end-to-end, two-stage, or self-supervised)
- Train and validate your models

### Phase 4: Evaluation 📊
- Measure performance metrics
- Analyze errors
- Test generalization

## 💻 Working on Your Solution

All your code should go in the `student_solutions/` directory:

```bash
student_solutions/
├── models/
│   └── your_model.py           # Your model architecture
├── training/
│   └── train.py                # Training script
├── evaluation/
│   └── evaluate.py             # Evaluation script
└── utils/
    └── data_loader.py          # Data loading utilities
```

## 🔧 Useful Commands

### Generate Different Dataset Sizes

```bash
# Small dataset for quick testing (1K samples)
python main.py --save-dir ../data/test-1k --seed 42 --num-samples 1000

# Medium dataset (10K samples)
python main.py --save-dir ../data/RAVEN-10k --seed 42 --num-samples 10000

# Large dataset (50K samples)
python main.py --save-dir ../data/RAVEN-50k --seed 42 --num-samples 50000
```

### Generate Specific Configurations

```bash
# Only generate center_single configuration
python main.py --save-dir ../data/center-only --seed 42 --num-samples 5000 \
  --configurations center_single
```

### Run Tests

```bash
# Run unit tests
python -m pytest tests/
```

## 📊 Data Format Quick Reference

Each RAVEN problem consists of:

**`.npz` file** (NumPy arrays):
- `image`: 16 images (8 context + 8 candidates) - shape: (16, 160, 160)
- `target`: Correct answer index (0-7)
- `meta_matrix`: Symbolic rules - shape: (12, 9)
- `meta_target`: Rule vector - shape: (9,)
- `structure`: Hierarchical structure
- `meta_structure`: Binary structure representation
- `meta_answer_mods`: Candidate modifications

**`.xml` file**: Detailed symbolic annotations with complete structure and attributes

## 🤝 Collaboration Guidelines

- **Share ideas**, not complete solutions
- **Document your experiments** in notebooks
- **Use version control** (git) for your code
- **Ask questions** when stuck
- **Help others** when you can

## 📖 Additional Resources

### Papers
- **I-RAVEN**: Hu et al. (2021) - Original dataset paper
- **A-I-RAVEN & I-RAVEN-Mesh**: Małkiński & Mańdziuk (IJCAI 2025)

### Datasets
- [Attributeless-I-RAVEN on Hugging Face](https://huggingface.co/datasets/mikmal/attributeless-i-raven)
- [I-RAVEN-Mesh on Hugging Face](https://huggingface.co/datasets/mikmal/i-raven-mesh)

### Related Projects
- [Main RAVEN project](https://github.com/mikomel/raven)
- [Methods and experiments](https://github.com/mikomel/raven-generalization)

## ❓ FAQ

**Q: How much data should I generate?**  
A: Start with 1K samples for testing, then 10K for development. Use 50K+ for final training.

**Q: Can I use pre-trained models?**  
A: Yes! Using pre-trained CNNs (ResNet, ViT, etc.) is encouraged.

**Q: What framework should I use?**  
A: PyTorch, TensorFlow, or JAX - your choice!

**Q: How long does data generation take?**  
A: ~1-2 minutes for 1K samples, ~10-20 minutes for 10K samples.

**Q: Where should I save my trained models?**  
A: In `student_solutions/checkpoints/` (already in .gitignore)

## 🎓 Tips for Success

1. **Start simple**: Begin with one spatial configuration
2. **Visualize often**: Always check what your model is learning
3. **Iterate quickly**: Use small datasets for rapid prototyping
4. **Document everything**: Keep a research log
5. **Test incrementally**: Validate each component before moving on

## 📝 Deliverables

At the end of the project, you should have:

1. **Code**: Well-documented implementation in `student_solutions/`
2. **Notebooks**: Exploration and analysis in `notebooks/`
3. **Report**: Written analysis of your approach and results
4. **Presentation**: Slides and demo of your solution

## 🆘 Getting Help

- Check [TODO_ENGL.md](TODO_ENGL.md) for detailed instructions
- Review the provided code in `I-RAVEN/`
- Look at example notebooks in `notebooks/`
- Ask your instructor or TAs
- Discuss with classmates (without sharing solutions)

---

**Good luck with your project! 🚀**

Remember: The goal is not just to achieve high accuracy, but to understand how machines can learn abstract reasoning from visual data.

