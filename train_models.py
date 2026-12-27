from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone
from ml_utils import ROOT, load_data, make_preprocessor


def main():
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1500, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=250, random_state=42, class_weight='balanced'),
        'KNN': KNeighborsClassifier(n_neighbors=7),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42),
        'Gaussian Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }
    rows, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([('preprocess', make_preprocessor(X)), ('model', estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        score = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, 'predict_proba') else pred
        try: auc = roc_auc_score(y_test, score)
        except ValueError: auc = float('nan')
        cv = cross_val_score(clone(pipe), X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='f1').mean()
        rows.append({'Model': name, 'Accuracy': accuracy_score(y_test,pred), 'Precision': precision_score(y_test,pred,zero_division=0), 'Recall': recall_score(y_test,pred,zero_division=0), 'F1': f1_score(y_test,pred,zero_division=0), 'ROC_AUC': auc, 'CV_F1': cv})
        fitted[name] = pipe
        print(f'{name}: F1={rows[-1]["F1"]:.3f}, Accuracy={rows[-1]["Accuracy"]:.3f}')
    results = pd.DataFrame(rows).sort_values('F1', ascending=False)
    (ROOT/'outputs').mkdir(exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    results.to_csv(ROOT/'outputs'/'model_comparison.csv', index=False)
    best_name = results.iloc[0]['Model']
    joblib.dump(fitted[best_name], ROOT/'models'/'best_model.joblib')
    (ROOT/'outputs'/'best_model.json').write_text(json.dumps({'best_model': best_name, 'target': 'TenYearCHD', 'random_state': 42}, indent=2))
    print('\nSaved best model:', best_name)
    print('Comparison:', ROOT/'outputs'/'model_comparison.csv')

if __name__ == '__main__':
    main()
