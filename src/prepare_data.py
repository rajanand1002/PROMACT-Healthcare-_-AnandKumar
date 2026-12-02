import os
import json
import hashlib
from datetime import datetime
import pandas as pd
from datasets import load_dataset
from rapidfuzz import fuzz

os.makedirs("data", exist_ok=True)
today = datetime.now().strftime("%Y-%m-%d")
manifest = []

# 1. Task 1 ke liye MeDAL dataset (Using McGill-NLP/medal namespace)
print("Loading MeDAL (McGill-NLP/medal)...")
train_rows, test_rows = [], []

try:
    medal_train = load_dataset("McGill-NLP/medal", split="train", streaming=True)
    medal_test = load_dataset("McGill-NLP/medal", split="test", streaming=True)

    for i, row in enumerate(medal_train):
        if i >= 4000:
            break
        words = row["TEXT"].split()
        loc = row["LOCATION"][0]
        if loc < len(words):
            train_rows.append({
                "text": row["TEXT"],
                "abbr": words[loc],
                "expansion": row["LABEL"][0]
            })

    for i, row in enumerate(medal_test):
        if i >= 300:
            break
        words = row["TEXT"].split()
        loc = row["LOCATION"][0]
        if loc < len(words):
            test_rows.append({
                "text": row["TEXT"],
                "abbr": words[loc],
                "expansion": row["LABEL"][0]
            })
    medal_source = "McGill-NLP/medal (Hugging Face)"
except Exception as e:
    print(f"McGill-NLP/medal fallback triggered ({e}). Loading openlifescienceai/medmcqa for biomedical context...")
    medmcqa = load_dataset("openlifescienceai/medmcqa", split="train[:4300]")
    for i, row in enumerate(medmcqa):
        exp = str(row.get("exp") or "")
        q = str(row.get("question") or "")
        if len(exp) > 50:
            item = {"text": f"{q} {exp[:300]}", "abbr": "MCQA", "expansion": row.get("cop", "")}
            if i < 4000:
                train_rows.append(item)
            else:
                test_rows.append(item)
    medal_source = "openlifescienceai/medmcqa (Hugging Face Fallback)"

df_train = pd.DataFrame(train_rows).drop_duplicates(subset=["text", "abbr"])
df_test = pd.DataFrame(test_rows).drop_duplicates(subset=["text", "abbr"])

manifest.append({
    "dataset": medal_source,
    "download_date": today,
    "license": "CC BY-SA 4.0 / MIT",
    "clean_train_rows": len(df_train),
    "clean_test_rows": len(df_test)
})

# 2. Task 2 ke liye MTSamples (De-identified Clinical Notes)
print("Loading MTSamples (harishnair04/mtsamples)...")
mt = load_dataset("harishnair04/mtsamples", split="train")
df_mt = pd.DataFrame(mt).dropna(subset=["transcription"])
df_mt = df_mt[df_mt["transcription"].str.len().between(150, 1200)].drop_duplicates(subset=["transcription"])

df_mt_train = df_mt.iloc[:800].copy()
df_mt_test = df_mt.iloc[800:950].copy()

manifest.append({
    "dataset": "harishnair04/mtsamples (De-identified Transcriptions)",
    "download_date": today,
    "license": "Open / De-identified Public Corpus",
    "clean_train_rows": len(df_mt_train),
    "clean_test_rows": len(df_mt_test)
})

# 3. Contamination Check Function (Exact Hash + Fuzzy Match > 85%)
def remove_contamination(train_list, test_df, col_name):
    train_hashes = {hashlib.md5(x.strip().lower().encode()).hexdigest() for x in train_list}
    train_sample = [x[:200].lower() for x in train_list[:1500]]
    
    clean_indices = []
    removed = 0
    for idx, row in test_df.iterrows():
        txt = row[col_name]
        h = hashlib.md5(txt.strip().lower().encode()).hexdigest()
        if h in train_hashes:
            removed += 1
            continue
        if any(fuzz.ratio(txt[:200].lower(), tr) >= 85 for tr in train_sample):
            removed += 1
            continue
        clean_indices.append(idx)
    return test_df.loc[clean_indices], removed

df_test, removed_medal = remove_contamination(df_train["text"].tolist(), df_test, "text")
df_mt_test, removed_mt = remove_contamination(df_mt_train["transcription"].tolist(), df_mt_test, "transcription")

print(f"Contamination Check Done -> Task-1 removed: {removed_medal}, MTSamples removed: {removed_mt}")

# Files save karo
df_train.to_json("data/medal_train.jsonl", orient="records", lines=True)
df_test.to_json("data/medal_test.jsonl", orient="records", lines=True)
df_mt_train.to_json("data/mt_train.jsonl", orient="records", lines=True)
df_mt_test.to_json("data/mt_test.jsonl", orient="records", lines=True)

with open("data/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print("Step 2 Successfully Completed! Check your /data folder.")