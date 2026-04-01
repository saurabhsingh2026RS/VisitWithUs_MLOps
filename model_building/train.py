import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, classification_report
from huggingface_hub import login, HfApi

login(token=os.getenv('HF_TOKEN'))

# Load cleaned data from Hugging Face
train_df = pd.read_csv("https://huggingface.co/datasets/saurabhsingh2026RS/tourism-data/resolve/main/train.csv")
test_df  = pd.read_csv("https://huggingface.co/datasets/saurabhsingh2026RS/tourism-data/resolve/main/test.csv")

X_train = train_df.drop(columns=['ProdTaken'])
y_train = train_df['ProdTaken']
X_test  = test_df.drop(columns=['ProdTaken'])
y_test  = test_df['ProdTaken']

# Encode
cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
X_test  = pd.get_dummies(X_test,  columns=cat_cols, drop_first=True)
X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)

# Train with GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring='f1', n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# Evaluate
y_pred = best_model.predict(X_test)
print(f"Best params: {grid_search.best_params_}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# Save and upload
os.makedirs("tourism_project/model_building", exist_ok=True)
joblib.dump(best_model, "tourism_project/model_building/best_model.joblib")
joblib.dump(X_train.columns.tolist(), "tourism_project/model_building/model_columns.joblib")

api = HfApi()
for filename in ["best_model.joblib", "model_columns.joblib"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/model_building/{filename}",
        path_in_repo=filename,
        repo_id="saurabhsingh2026RS/tourism-package-predictor",
        repo_type="model"
    )
    print(f"Uploaded {filename} to model hub")
