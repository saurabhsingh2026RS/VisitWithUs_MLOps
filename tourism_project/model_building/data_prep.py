import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import login, HfApi
import os

login(token=os.getenv('HF_TOKEN'))

# Load raw data from Hugging Face
df = pd.read_csv("https://huggingface.co/datasets/saurabhsingh2026RS/tourism-data/resolve/main/tourism.csv")

# Clean data
df['Gender'] = df['Gender'].replace('Fe Male', 'Female')
df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')
df = df.drop(columns=['CustomerID', 'Unnamed: 0'], errors='ignore')

# Split
X = df.drop(columns=['ProdTaken'])
y = df['ProdTaken']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_df = X_train.copy()
train_df['ProdTaken'] = y_train
test_df = X_test.copy()
test_df['ProdTaken'] = y_test

# Save locally
os.makedirs("tourism_project/data", exist_ok=True)
train_df.to_csv("tourism_project/data/train.csv", index=False)
test_df.to_csv("tourism_project/data/test.csv", index=False)

# Upload to Hugging Face
api = HfApi()
for filename in ["train.csv", "test.csv"]:
    api.upload_file(
        path_or_fileobj=f"tourism_project/data/{filename}",
        path_in_repo=filename,
        repo_id="saurabhsingh2026RS/tourism-data",
        repo_type="dataset"
    )
    print(f"Uploaded {filename}")
