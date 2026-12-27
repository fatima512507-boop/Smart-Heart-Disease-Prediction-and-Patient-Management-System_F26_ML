"""Separate regression practice: predict continuous systolic BP, not heart disease class."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ml_utils import load_data


def main():
    df, _, _ = load_data()
    if 'age' not in df or 'sysBP' not in df:
        raise ValueError('Regression lab requires age and sysBP columns.')
    data = df[['age','sysBP']].dropna()
    X, y = data[['age']], data['sysBP']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42)
    models = {
        'Linear Regression': make_pipeline(StandardScaler(), LinearRegression()),
        'Polynomial Regression (degree 2)': make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression()),
        'Ridge': make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=1.0)),
        'Lasso': make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Lasso(alpha=.1, max_iter=10000)),
        'Gradient Descent (SGD)': make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), SGDRegressor(max_iter=3000, tol=1e-3, random_state=42))
    }
    print('Target: systolic blood pressure (sysBP). This is a learning exercise, not a medical model.')
    for name, model in models.items():
        model.fit(X_train,y_train); pred=model.predict(X_test)
        mse=mean_squared_error(y_test,pred)
        print(f'{name:32s} MAE={mean_absolute_error(y_test,pred):.2f} MSE={mse:.2f} RMSE={np.sqrt(mse):.2f} R2={r2_score(y_test,pred):.3f}')

if __name__ == '__main__': main()
