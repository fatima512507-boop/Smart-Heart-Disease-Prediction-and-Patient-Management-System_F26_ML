from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from ml_utils import ROOT, load_data, make_preprocessor

st.set_page_config(page_title='Smart Heart ML', page_icon='❤️', layout='wide')
st.title('Smart Heart Disease Prediction')
st.caption('Machine Learning academic project | Framingham-style risk classification')
st.warning('Academic prototype only. It is not a medical diagnosis or a substitute for professional medical care.')

with st.sidebar:
    st.header('Project controls')
    default = ROOT/'data'/'demo_heart.csv'
    uploaded = st.file_uploader('Upload Framingham CSV', type=['csv'])
    st.caption('Expected target column: TenYearCHD (0 = no, 1 = yes).')

@st.cache_data

def read_frame(file_bytes, file_name):
    if file_bytes is not None:
        import io
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_csv(file_name)

try:
    raw = read_frame(uploaded.getvalue() if uploaded else None, str(default))
    if 'TenYearCHD' not in raw.columns:
        st.error("CSV must contain a binary 'TenYearCHD' target column (0/1).")
        st.stop()
    raw['TenYearCHD'] = pd.to_numeric(raw['TenYearCHD'], errors='coerce')
    raw = raw.dropna(subset=['TenYearCHD'])
    raw['TenYearCHD'] = raw['TenYearCHD'].astype(int)
    raw = raw[raw['TenYearCHD'].isin([0,1])]
    if raw['TenYearCHD'].nunique() < 2:
        st.error('Target must contain both 0 and 1 classes.')
        st.stop()
except Exception as e:
    st.error(f'Could not load data: {e}')
    st.stop()

X = raw.drop(columns=['TenYearCHD','id'], errors='ignore')
y = raw['TenYearCHD']
if X.empty:
    st.error('No feature columns found in the dataset.')
    st.stop()

m1,m2,m3,m4 = st.columns(4)
m1.metric('Records', f'{len(raw):,}')
m2.metric('Features', X.shape[1])
m3.metric('No CHD cases', int((y==0).sum()))
m4.metric('CHD cases', int((y==1).sum()))

page = st.sidebar.radio('Navigate', ['Overview & EDA','Train and Compare Models','Predict a Sample','ML Concepts'])

if page == 'Overview & EDA':
    st.subheader('Dataset preview')
    st.dataframe(raw.head(15), use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.subheader('Target distribution')
        fig,ax=plt.subplots(); sns.countplot(x=y, ax=ax); ax.set_xlabel('TenYearCHD (0/1)'); st.pyplot(fig); plt.close(fig)
    with b:
        st.subheader('Missing values')
        missing=raw.isna().sum().sort_values(ascending=False)
        st.dataframe(missing[missing>0].rename('Missing count').to_frame(), use_container_width=True)
    numeric=raw.select_dtypes(include='number')
    if numeric.shape[1] > 1:
        st.subheader('Correlation heatmap')
        fig,ax=plt.subplots(figsize=(10,6)); sns.heatmap(numeric.corr(), cmap='coolwarm', center=0, ax=ax); st.pyplot(fig); plt.close(fig)
    st.subheader('Descriptive statistics')
    st.dataframe(raw.describe(include='all').T, use_container_width=True)

elif page == 'Train and Compare Models':
    st.subheader('Train/test split and model comparison')
    test_size=st.slider('Test set percentage', 10, 40, 20, 5)
    model_names=['Logistic Regression','Decision Tree','Random Forest','KNN','SVM (RBF)','Gaussian Naive Bayes','Gradient Boosting']
    chosen=st.multiselect('Choose algorithms', model_names, default=model_names)
    estimators={
        'Logistic Regression': LogisticRegression(max_iter=1500,class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=5,random_state=42,class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=250,random_state=42,class_weight='balanced'),
        'KNN': KNeighborsClassifier(n_neighbors=7),
        'SVM (RBF)': SVC(kernel='rbf',probability=True,class_weight='balanced',random_state=42),
        'Gaussian Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }
    if st.button('Train selected models', type='primary'):
        if not chosen:
            st.error('Select at least one model.')
        else:
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size/100,random_state=42,stratify=y)
            rows=[]; fitted={}
            bar=st.progress(0)
            for i,name in enumerate(chosen):
                pipe=Pipeline([('preprocess',make_preprocessor(X)),('model',estimators[name])])
                pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
                proba=pipe.predict_proba(Xte)[:,1] if hasattr(pipe,'predict_proba') else pred
                try: auc=roc_auc_score(yte,proba)
                except ValueError: auc=float('nan')
                rows.append({'Model':name,'Accuracy':accuracy_score(yte,pred),'Precision':precision_score(yte,pred,zero_division=0),'Recall':recall_score(yte,pred,zero_division=0),'F1-score':f1_score(yte,pred,zero_division=0),'ROC-AUC':auc})
                fitted[name]=pipe; bar.progress((i+1)/len(chosen))
            results=pd.DataFrame(rows).sort_values('F1-score',ascending=False)
            st.session_state['results']=results
            st.session_state['fitted']=fitted
            st.session_state['test_data']=(Xte,yte)
    if 'results' in st.session_state:
        st.dataframe(st.session_state['results'].style.format(precision=3),use_container_width=True)
        st.bar_chart(st.session_state['results'].set_index('Model')[['Accuracy','Precision','Recall','F1-score']])
        best=st.session_state['results'].iloc[0]['Model']
        st.success(f"Best model by F1-score on this test split: {best}")
        Xte,yte=st.session_state['test_data']; model=st.session_state['fitted'][best]; pred=model.predict(Xte)
        c1,c2=st.columns(2)
        with c1:
            st.subheader('Confusion matrix')
            fig,ax=plt.subplots(); sns.heatmap(confusion_matrix(yte,pred),annot=True,fmt='d',cmap='Blues',ax=ax); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); st.pyplot(fig); plt.close(fig)
        with c2:
            st.subheader('Classification report')
            st.code(classification_report(yte,pred,zero_division=0))
        if st.button('Save best model'):
            import joblib
            (ROOT/'models').mkdir(exist_ok=True)
            joblib.dump(model,ROOT/'models'/'best_model.joblib')
            st.success('Saved to models/best_model.joblib')

elif page == 'Predict a Sample':
    st.subheader('Try a sample prediction')
    st.info('Train models first in the previous section. Enter feature values below to test the selected best model.')
    if 'fitted' not in st.session_state:
        st.warning('Please train at least one model first.')
    else:
        best=st.session_state['results'].iloc[0]['Model']; model=st.session_state['fitted'][best]
        values={}
        cols=st.columns(3)
        for i,col in enumerate(X.columns):
            series=X[col]
            with cols[i%3]:
                if pd.api.types.is_numeric_dtype(series):
                    med=float(series.median()) if series.notna().any() else 0.0
                    values[col]=st.number_input(col, value=med)
                else:
                    opts=series.dropna().astype(str).unique().tolist()
                    values[col]=st.selectbox(col,opts if opts else ['Unknown'])
        if st.button('Predict risk class',type='primary'):
            sample=pd.DataFrame([values],columns=X.columns)
            prediction=int(model.predict(sample)[0])
            probability=float(model.predict_proba(sample)[0,1]) if hasattr(model,'predict_proba') else None
            st.metric('Model output', 'Higher-risk class (1)' if prediction==1 else 'Lower-risk class (0)')
            if probability is not None: st.metric('Estimated model probability for class 1',f'{probability:.1%}')
            st.caption('This is an educational model output, not a personal medical risk assessment.')

else:
    st.subheader('ML concepts demonstrated')
    concepts={
      'Supervised learning':'The model learns from labelled examples; TenYearCHD is the label.',
      'Preprocessing':'Median/mode imputation, one-hot encoding and feature scaling are inside a pipeline to prevent leakage.',
      'Train/test split':'A held-out test set estimates performance on unseen rows; stratification preserves class proportions.',
      'Logistic Regression':'A classification algorithm that estimates class probabilities using a logistic function.',
      'Decision Tree':'Learns rule-based feature splits; max_depth limits complexity.',
      'Random Forest':'Combines many decision trees to reduce variance.',
      'KNN':'Predicts using the labels of nearby observations; scaling matters.',
      'SVM':'Finds a separating boundary; RBF kernel can model nonlinear boundaries.',
      'Naive Bayes':'Uses Bayes theorem with a conditional-independence assumption.',
      'Gradient Boosting':'Builds learners sequentially, each correcting earlier errors.',
      'Metrics':'Accuracy, precision, recall, F1 and ROC-AUC describe different aspects of performance.',
      'Cross-validation':'Repeated train/validation folds provide a more stable estimate; see train_models.py.',
      'Regression topics':'Run python regression_lab.py for linear/polynomial regression, Ridge, Lasso, SGD, MAE, MSE and RMSE.'
    }
    for title,desc in concepts.items(): st.markdown(f'**{title}** — {desc}')
    st.info('Run `python regression_lab.py` in the VS Code terminal to practise regression concepts separately from the binary disease classification task.')
