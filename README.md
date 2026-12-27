# Smart Heart Disease Prediction — Machine Learning Project

A beginner-friendly VS Code project using the Framingham-style heart-risk dataset structure.

## Important dataset note
The included `data/demo_heart.csv` is **synthetic demonstration data**, not real patient data and not suitable for clinical conclusions. Replace it with the Framingham CSV supplied by your teacher or downloaded from the approved course source. The expected target column is `TenYearCHD` (0/1). The app also accepts common Framingham column names and automatically uses available numeric/categorical columns.

## Run in VS Code (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Train models from the terminal
```powershell
python train_models.py
```

The script saves the best pipeline to `models/best_model.joblib` and a model comparison CSV to `outputs/model_comparison.csv`.

## Replace the dataset
1. Put your real CSV in the `data` folder, e.g. `data/framingham.csv`.
2. In the Streamlit sidebar, choose that file, or replace `data/demo_heart.csv`.
3. Ensure the target column is `TenYearCHD` and contains 0/1 values.

## Included ML concepts
- Supervised binary classification
- Data inspection, missing-value handling and preprocessing
- One-hot encoding and standardization
- Train/test split and stratified sampling
- Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Gaussian Naive Bayes and Gradient Boosting
- Accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix
- Cross-validation and model comparison
- Correlation heatmap and exploratory data analysis
- Feature importance (where supported)
- A separate regression lab demonstrating Linear, Polynomial, Ridge and Lasso regression, MSE/MAE/RMSE and gradient descent intuition

## Safety
This is an academic learning prototype only. Predictions are not medical advice, diagnosis, or a substitute for a qualified clinician.
