from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
TARGET = 'TenYearCHD'

def load_data(path=None):
    path = Path(path) if path else ROOT / 'data' / 'demo_heart.csv'
    if not path.exists():
        raise FileNotFoundError(f'Dataset not found: {path}')
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing. Rename your 0/1 outcome column to TenYearCHD.")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    df = df[df[TARGET].isin([0, 1])]
    if df[TARGET].nunique() < 2:
        raise ValueError('Target must contain both classes 0 and 1.')
    X = df.drop(columns=[TARGET]).drop(columns=['id'], errors='ignore')
    y = df[TARGET]
    return df, X, y

def make_preprocessor(X):
    numeric = X.select_dtypes(include=['number']).columns.tolist()
    categorical = X.select_dtypes(exclude=['number']).columns.tolist()
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num', num_pipe, numeric), ('cat', cat_pipe, categorical)])
