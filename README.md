# Iris Flower Classification (`programmation-analyse-python-projet`)

A supervised Machine Learning classification project built with Python and `scikit-learn` that trains a **k-Nearest Neighbors (k-NN)** model to identify three species of Iris flowers (*Iris setosa*, *Iris versicolor*, and *Iris virginica*) from sepal and petal measurements.

---

## Project Structure

```text
programmation-analyse-python-projet/
├── images/
│   ├── setosa.jpg                   # Reference photo for Iris setosa
│   ├── versicolor.jpg               # Reference photo for Iris versicolor
│   └── virginica.jpg                # Reference photo for Iris virginica
├── notebooks/
│   └── presentation_iris.ipynb      # Interactive visual exploration, plots, and demo
├── src/
│   └── train.py                     # Standalone training, evaluation, and inference script
├── .gitignore                       # Ignored cache, environment, and temporary files
├── README.md                        # Project documentation
└── requirements.txt                 # Python package dependencies
```

## Getting Started

1. **Create and activate the Conda environment**
   ```bash
   conda create -n lbs-python python=3.11 -y && conda activate lbs-python

2. **Install packages**
   ``` 
   bash pip install -r requirements.txt

3. **Run the python script**
   ```bash
   python src/train.py

4. **Start the notebook**
   ```bash
   jupyter notebook