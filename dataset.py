import torch
from torch.utils.data import Dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer
import joblib

# Switch to "emilyalsentzer/Bio_ClinicalBERT" for full clinical domain pretraining
# Line 10 in dataset.py:
TEXT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

FEATURE_COLS = [
    "age", "heart_rate", "systolic_bp", "diastolic_bp", "resp_rate",
    "spo2", "temp_c", "lactate", "creatinine", "wbc", "gcs"
]

class ICUMultimodalDataset(Dataset):
    def __init__(self, tabular_data, notes, labels, tokenizer, max_len=128):
        self.tabular_data = torch.tensor(tabular_data, dtype=torch.float32)
        self.notes = list(notes)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.notes[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "tabular": self.tabular_data[idx],
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": self.labels[idx]
        }

def prepare_dataloaders(csv_path="icu_data.csv", batch_size=32):
    df = pd.read_csv(csv_path)
    
    # Convert PyArrow-backed columns to standard NumPy arrays / Python lists
    X_tab = df[FEATURE_COLS].to_numpy(dtype="float32")
    X_text = df["clinical_note"].astype(str).tolist()
    y = df["mortality"].to_numpy(dtype="int64")

    X_tab_train, X_tab_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
        X_tab, X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit scaler only on training data to prevent data leakage
    scaler = StandardScaler()
    X_tab_train = scaler.fit_transform(X_tab_train)
    X_tab_test = scaler.transform(X_tab_test)
    joblib.dump(scaler, "scaler.pkl")

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)

    train_dataset = ICUMultimodalDataset(X_tab_train, X_text_train, y_train, tokenizer)
    test_dataset = ICUMultimodalDataset(X_tab_test, X_text_test, y_test, tokenizer)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, (X_tab_train, X_tab_test, y_train, y_test)