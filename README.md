# Salary Prediction Using Machine Learning

## Project Overview

This project explores the **Adult Income (salary) dataset** and builds machine-learning models to estimate whether an individual's income falls into one of two categories:

- `<=50K` — encoded as `0`
- `>50K` — encoded as `1`

The work is implemented in the Jupyter Notebook `Salary_Prediction_Classification.ipynb`. It includes data inspection, exploratory data analysis (EDA), data cleaning, feature preparation, model training, and model evaluation.

> **Important:** Although the notebook filename includes “Classification”, its final modelling section uses regression estimators and regression metrics to predict a binary-encoded target. It is therefore implemented as a regression-based approach to a binary income target, not as a conventional classification workflow.

## Dataset

The notebook uses a CSV file named **`salary.csv`**. The uploaded dataset output in the notebook shows:

- **Rows:** 32,561
- **Columns:** 15
- **Target column:** `salary`

The columns shown in the notebook are:

`age`, `workclass`, `fnlwgt`, `education`, `education-num`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country`, and `salary`.

The target contains the income labels `<=50K` and `>50K`.

The CSV is not included with the notebook. You must provide `salary.csv` separately when running the project.

## Technologies and Libraries

- Python
- Jupyter Notebook / Google Colab
- pandas — data loading and manipulation
- NumPy — numerical operations
- Matplotlib — visualizations
- Seaborn — statistical visualizations
- scikit-learn — preprocessing, train-test splitting, models, and evaluation

## Project Workflow

### 1. Import libraries
Imports pandas, NumPy, Matplotlib, Seaborn, and the required scikit-learn modules.

### 2. Load and inspect the data
Loads the CSV dataset and examines its shape, first and last records, data types, numerical and categorical columns, descriptive statistics, duplicate records, and salary distribution.

### 3. Exploratory Data Analysis
The notebook explores salary distribution and relationships between salary and selected features, including:

- Working hours per week
- Age
- Occupation
- Native country

It creates histograms, box plots, a strip plot, a bar plot, and a correlation heatmap.

### 4. Data cleaning
The notebook:
- Removes leading and trailing spaces from selected text columns.
- Replaces `?` values with missing values.
- Fills numerical missing values with the median.
- Fills categorical missing values with the mode in an exploratory preprocessing section.
- Detects duplicate rows and removes duplicates.
- Checks potential outliers using the interquartile range (IQR) and box plots.

### 5. Feature preparation
The salary target is converted to numeric values:

| Salary category | Encoded value |
|---|---:|
| `<=50K` | 0 |
| `>50K` | 1 |

The notebook also creates age groups (`Young`, `Middle-Aged`, `Senior`) and education categories (`Undergraduate`, `Graduate`, `Postgraduate`) for analysis.

For the final modelling workflow, numerical features are imputed using the median and scaled using `StandardScaler`. Categorical features are imputed using the most frequent value and encoded using `OneHotEncoder` with `handle_unknown='ignore'`. A `ColumnTransformer` combines these preprocessing steps.

### 6. Train-test split
The final modelling section splits the data into training and testing sets using an 80:20 split. The notebook sets `random_state=42`.

### 7. Model training
The notebook trains and compares four regression models:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor (`n_estimators=100`)
4. Gradient Boosting Regressor

Each model is combined with the preprocessing steps in a scikit-learn `Pipeline`.

### 8. Model evaluation
The models are evaluated using:

- **MAE:** Mean Absolute Error
- **MSE:** Mean Squared Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of determination

The notebook displays a comparison table, selects the model with the lowest RMSE, and plots RMSE values for the four models.

## Results Recorded in the Notebook

The saved notebook output contains the following evaluation results:

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Linear Regression | 0.266816 | 0.118110 | 0.343672 | 0.363775 |
| Decision Tree | 0.187308 | 0.187308 | 0.432791 | -0.008971 |
| Random Forest | 0.190353 | 0.103324 | 0.321440 | 0.443426 |
| Gradient Boosting | 0.207932 | 0.095855 | 0.309604 | 0.483660 |

**Best model according to the notebook's lowest-RMSE selection:** Gradient Boosting Regressor.

Its recorded RMSE is **0.309604**, and its recorded R² score is **0.483660**. These are the outputs saved in the notebook; rerunning the notebook may produce different values if the data or execution environment changes.

## How to Run the Project

### Option 1: Google Colab

1. Open Google Colab.
2. Upload `Salary_Prediction_Classification.ipynb`.
3. Upload the `salary.csv` dataset when prompted by the notebook's upload cell.
4. Run the notebook cells in order.

**Execution note:** Later cells in the notebook load the dataset from `/content/salary.csv`. Make sure the uploaded CSV is named exactly `salary.csv` and is available at that path in Colab. The initial upload cell and later hard-coded file-loading cells are separate loading approaches.

### Option 2: Jupyter Notebook

1. Install Python and Jupyter Notebook.
2. Install the required packages:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. Place `Salary_Prediction_Classification.ipynb` and `salary.csv` in the same working directory.
4. Open Jupyter Notebook and run the notebook cells in order.

**Execution note:** The notebook contains Google Colab-specific upload code (`from google.colab import files`) and Colab-specific dataset paths (`/content/salary.csv`). These cells need to be adapted when running locally in Jupyter Notebook.

## Notes and Limitations

- The final target is binary (`0` or `1`), but the final models are regression models. For a standard salary classification project, use classifiers such as Logistic Regression, Decision Tree Classifier, Random Forest Classifier, or Gradient Boosting Classifier, and evaluate them with classification metrics such as accuracy, precision, recall, F1-score, and ROC-AUC.
- The notebook contains multiple exploratory/preprocessing sections. The final modelling pipeline is the section that creates the model comparison table.
- The notebook initially uses a `stratify=y` split in an earlier preparation section, while the final model comparison section uses a split without `stratify`.
- In the final modelling pipeline, preprocessing is fitted on the training data through the pipeline, then applied to the test data. This helps avoid fitting preprocessing transformations on the test set.
- The saved results should be treated as the notebook's recorded run, not as a guarantee of performance on new data.

## Repository Contents

```text
.
├── Salary_Prediction_Classification.ipynb
├── salary.csv                         # Dataset required to run the notebook
└── README.md
```

## Conclusion

This project examines the factors associated with income categories and demonstrates a complete machine-learning workflow, from dataset exploration and cleaning to feature preprocessing, model comparison, and evaluation. In the saved notebook run, the Gradient Boosting Regressor achieved the lowest RMSE among the four tested regression models.
