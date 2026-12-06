# TODO - Symbolic Representation Learning Project

## 🎯 Project Objective

Develop machine learning algorithms capable of learning **symbolic representations** from **images** of RAVEN-I matrices.

The challenge: your model must automatically discover abstract rules (Constant, Progression, Arithmetic, Distribute_Three) and attributes (Number, Position, Type, Size, Color) by observing only the images.

---

## 📦 Available Data

### Generated file formats

For each RAVEN problem, you have **2 files**:

#### 1. **`.npz` file** (NumPy) - Main data
```python
data = np.load('RAVEN_0_train.npz')
# Content:
# - data['image']           : 16 images (8 context + 8 candidates) - shape: (16, 160, 160)
# - data['target']          : Index of correct answer (0-7)
# - data['meta_matrix']     : Symbolic rules - shape: (12, 9)
# - data['meta_target']     : Rule vector - shape: (9,)
# - data['structure']       : Hierarchical structure (list)
# - data['meta_structure']  : Binary representation of structure
# - data['meta_answer_mods']: Candidate modifications - shape: (16, 5) or (24, 5)
```

#### 2. **`.xml` file** - Detailed symbolic representation
- Complete structure of each panel
- Attributes of each entity (position, type, size, color, angle)
- Applied rules
- Modifications for each candidate

### Symbolic representations

#### **Rules** (4 types)
- `Constant`: The attribute remains constant
- `Progression`: The attribute progresses regularly
- `Arithmetic`: Arithmetic relationship between elements
- `Distribute_Three`: Distribution of 3 different values

#### **Attributes** (5 types)
- `Number`: Number of objects (0-9)
- `Position`: Spatial position of objects
- `Type`: Geometric shape (triangle, square, pentagon, hexagon, circle, line)
- `Size`: Object size (6 levels)
- `Color`: Grayscale level (10 levels)

#### **Spatial configurations** (7 types)
- `center_single`: One object in the center
- `distribute_four`: 4 distributed objects
- `distribute_nine`: 9 objects in a grid
- `left_center_single_right_center_single`: Objects on left and right
- `up_center_single_down_center_single`: Objects on top and bottom
- `in_center_single_out_center_single`: Inner and outer objects
- `in_distribute_four_out_center_single`: Complex combination

---

## 🚀 Project Steps

### **Phase 1: Data Generation**

#### Task 1.1: Environment setup
```bash
# Create virtual environment
python3.9 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

#### Task 1.2: Generate a small test dataset
```bash
cd I-RAVEN
# Generate 1000 samples for testing
python main.py --save-dir ../data/test-1k --seed 42 --num-samples 1000
```

#### Task 1.3: Generate the complete dataset
```bash
# Generate 10,000 samples (or more depending on your needs)
python main.py --save-dir ../data/RAVEN-10k --seed 42 --num-samples 10000

# For a larger dataset (optional)
python main.py --save-dir ../data/RAVEN-50k --seed 42 --num-samples 50000
```

**Expected result**: Folders with `.npz` and `.xml` files organized by configuration.

---

### **Phase 2: Data Exploration**

#### Task 2.1: Load and visualize data
Create an `exploration.ipynb` notebook to:
- Load a `.npz` file
- Display the 8 context images in a 3×3 grid
- Display the 8 candidates
- Visually identify the correct answer
- Examine symbolic representations (`meta_matrix`, `meta_target`)

#### Task 2.2: Analyze symbolic representations
- Parse `.xml` files to understand the structure
- Decode `meta_matrix`: which rule applies to which attribute?
- Understand the `meta_answer_mods` format: which attributes are modified in wrong answers?

#### Task 2.3: Dataset statistics
- Distribution of rules
- Distribution of spatial configurations
- Distribution of object types
- Train/val/test split (60%/20%/20%)

---

### **Phase 3: Model Development**

#### Approach 1: End-to-End Learning
**Objective**: Directly predict symbolic rules from images

**Suggested architecture**:
- CNN encoder to extract features from each panel
- Relational reasoning network (Relation Network, Transformer)
- Multi-task decoder to predict:
  - Applied rules (4-class classification)
  - Concerned attributes (5-class multi-label classification)
  - Spatial structure (7-class classification)

**Metrics**:
- Rule prediction accuracy
- Attribute prediction accuracy
- Problem-solving accuracy (choosing the correct answer)

#### Approach 2: Two-Stage Learning
**Stage 1**: Symbolic attribute extraction
- Train a model to predict attributes of each panel (Number, Position, Type, Size, Color)
- Use XML annotations as supervision

**Stage 2**: Rule inference
- From extracted attributes, infer rules through symbolic reasoning
- Compare with ground-truth rules

#### Approach 3: Self-Supervised Learning
- Pre-training by missing panel prediction
- Fine-tuning on rule prediction task
- Evaluation of learned representation quality

---

### **Phase 4: Evaluation and Analysis**

#### Task 4.1: Performance metrics
- **Accuracy**: Percentage of correctly predicted rules
- **F1-Score**: For each rule type and attribute
- **Confusion matrix**: Identify systematic errors

#### Task 4.2: Error analysis
- Which rules are hardest to learn?
- Which attributes are hardest to extract?
- Are there more difficult spatial configurations?

#### Task 4.3: Generalization
- Performance on test set
- Generalization to new configurations (optional: generate Attributeless-I-RAVEN datasets)

---

## 📚 Useful Resources

### Provided code
- `I-RAVEN/main.py`: Dataset generation
- `I-RAVEN/rendering.py`: Visualization functions (`imshow`, `imsave`, `generate_matrix_answer`)
- `I-RAVEN/serialize.py`: Symbolic representation serialization
- `I-RAVEN/api.py`: Utilities for data manipulation

### Reference papers
- **Original I-RAVEN**: Hu et al. (2021)
- **A-I-RAVEN and I-RAVEN-Mesh**: Małkiński & Mańdziuk (IJCAI 2025)
- Datasets available on [Hugging Face](https://huggingface.co/datasets/mikmal/attributeless-i-raven)

---

## ✅ Expected Deliverables

1. **Code**:
   - Data generation scripts
   - Exploration notebooks
   - Model implementations
   - Training and evaluation scripts

2. **Report**:
   - Description of tested approaches
   - Quantitative results (tables, graphs)
   - Error analysis
   - Discussion on limitations and perspectives

3. **Presentation**:
   - Slides summarizing the project
   - Model demonstration on examples

---

## 🎓 Tips

- **Start simple**: First test on a single spatial configuration
- **Visualize**: Regularly display predictions vs ground-truth
- **Iterate**: Start by predicting a single attribute, then increase complexity
- **Document**: Keep track of your experiments (hyperparameters, results)
- **Collaborate**: Share your findings with other students

Good luck! 🚀

