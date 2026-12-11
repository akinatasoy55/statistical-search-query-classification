import glob
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def clean_turkish_query(text: str) -> str:
    """
    Normalizes Turkish search queries by converting to lowercase, removing 
    special characters, filtering out purely numeric strings, and dropping 
    short tokens (<3 characters).
    """
    if not isinstance(text, str):
        return ""
    
    # Turkish-aware lowercasing
    text = text.replace("İ", "i").replace("I", "ı").lower()
    
    # Keep only Turkish alphabet characters and whitespace
    text = re.sub(r"[^a-zçğıöşü\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    
    # Exclude purely numeric or overly short queries
    if text.isdigit() or len(text) < 3:
        return ""
        
    return text


def train_and_evaluate(train_path: str):
    """
    Loads labeled search queries, trains a TF-IDF + Logistic Regression 
    classifier, and evaluates performance on a hold-out test split.
    """
    print(f"Loading training data from: {train_path}")
    df = pd.read_excel(train_path)
    
    # Standardize column names (expects query text in col 0, domain label in col 1)
    df = df.iloc[:, [0, 1]].copy()
    df.columns = ["query", "domain"]
    df.dropna(subset=["query", "domain"], inplace=True)
    
    # Preprocess text
    df["clean_query"] = df["query"].astype(str).apply(clean_turkish_query)
    df = df[df["clean_query"] != ""].copy()
    
    # Encode target domain labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["domain"])
    
    # Train-test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_query"], y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Feature extraction using sublinear TF-IDF with unigrams and bigrams
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    
    # Multi-class Logistic Regression model
    model = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    print(f"\nModel Evaluation Results:")
    print(f"Accuracy         : {acc:.4f}")
    print(f"Weighted F1-Score: {f1:.4f}\n")
    
    return vectorizer, label_encoder, model


def batch_predict_logs(raw_files_pattern: str, output_path: str, vectorizer, label_encoder, model):
    """
    Iterates through raw search log files, applies identical preprocessing, 
    predicts statistical domains, and exports a unified dataset.
    """
    file_paths = sorted(glob.glob(raw_files_pattern))
    if not file_paths:
        print(f"No files matched pattern: {raw_files_pattern}")
        return
        
    processed_chunks = []
    
    for path in file_paths:
        print(f"Processing batch file: {os.path.basename(path)}")
        df_raw = pd.read_excel(path)
        
        # Extract timestamp (col 0) and search URL/query (col 1)
        df_temp = df_raw.iloc[:, [0, 1]].copy()
        df_temp.columns = ["log_date", "request_url"]
        
        df_temp["clean_query"] = df_temp["request_url"].astype(str).apply(clean_turkish_query)
        valid_mask = df_temp["clean_query"] != ""
        
        if valid_mask.any():
            X_batch = vectorizer.transform(df_temp.loc[valid_mask, "clean_query"])
            y_batch_pred = model.predict(X_batch)
            df_temp.loc[valid_mask, "predicted_domain"] = label_encoder.inverse_transform(y_batch_pred)
        else:
            df_temp["predicted_domain"] = np.nan
            
        # Merge predictions back to original records (excluding sensitive columns if needed)
        df_merged = df_raw.copy()
        df_merged["predicted_domain"] = df_temp["predicted_domain"]
        processed_chunks.append(df_merged)
        
    combined_df = pd.concat(processed_chunks, ignore_index=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined_df.to_excel(output_path, index=False)
    print(f"\nBatch inference complete. Total rows processed: {len(combined_df)}")
    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    TRAIN_DATA_PATH = os.path.join("data", "labeled_search_queries.xlsx")
    RAW_LOGS_PATTERN = os.path.join("data", "raw_logs_*.xlsx")
    OUTPUT_FILE_PATH = os.path.join("output", "classified_search_logs.xlsx")
    
    if os.path.exists(TRAIN_DATA_PATH):
        vec, le, clf = train_and_evaluate(TRAIN_DATA_PATH)
        batch_predict_logs(RAW_LOGS_PATTERN, OUTPUT_FILE_PATH, vec, le, clf)
    else:
        print(f"Training dataset not found at '{TRAIN_DATA_PATH}'. Please place your dataset in the 'data/' directory.")
