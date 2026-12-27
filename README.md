# Titanic Survival Prediction

A Jupyter notebook exploring binary classification on the Titanic passenger dataset. It covers data gathering, exploratory analysis, preprocessing, model fitting, and comparison of classification algorithms for the target `Survived`.

## Models explored

The notebook includes experiments with:
- Support Vector Classifier (SVC)
- Gaussian Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier

It uses a validation split and also explores cross-validation scores for selected models.

## Repository contents

- `Titanic Survival.ipynb` — data analysis and model-comparison notebook.
- `titanic.csv` — passenger dataset.

## Run locally

```bash
git clone https://github.com/chanduchowdary8978/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
python -m pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
jupyter notebook "Titanic Survival.ipynb"
```

Run the notebook cells in order and keep `titanic.csv` in the working directory.

## Evaluation caveats

The validation and cross-validation scores in the notebook are specific to its preprocessing and split. The notebook's 100-fold cross-validation setting is unusually granular for this dataset and should be reviewed for fold-size stability. All preprocessing must be fitted within each training fold to avoid leakage. This is a historical educational dataset exercise, not a model with real-world predictive or causal relevance.

---

## Visual workflow

```mermaid
flowchart TD
    A(["Titanic passenger data"]) --> B["Inspect target and features"]
    B --> C["Explore distributions and missingness"]
    C --> D["Preprocess passenger features"]
    D --> E["Validation split / cross-validation"]
    E --> F["Train candidate classifiers"]
    F --> G["Logistic Regression"]
    F --> H["SVC / LinearSVC"]
    F --> I["Gaussian Naive Bayes"]
    G --> J["Compare validation metrics"]
    H --> J
    I --> J
    J --> K(["Interpret survival predictions"])
    classDef data fill:#e8f1ff,stroke:#356ac3,color:#142b4d
    classDef prep fill:#f1eaff,stroke:#7952b3,color:#30204b
    classDef model fill:#fff2d9,stroke:#b7791f,color:#4a3210
    classDef result fill:#e6f5ed,stroke:#27835a,color:#153d2b
    class A data
    class B,C,D,E prep
    class F,G,H,I model
    class J,K result
```

Preprocessing must be fitted inside each training fold; cross-validation scores are meaningful only when leakage is prevented.
