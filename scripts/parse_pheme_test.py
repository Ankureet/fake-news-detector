import tarfile
import json
import os
import pandas as pd
from collections import defaultdict, Counter

archive_path = r'C:\Users\Hp\.gemini\antigravity\scratch\fake_news_robustness\datasets\raw\pheme\PHEME_veracity.tar.bz2'
tf = tarfile.open(archive_path)

records = []
excluded_records = []

# Map thread_id -> annotation
annotations = {}
source_tweets = {}

# Also keep track of members by path
print("Reading archive members...")
for m in tf:
    if not m.isfile() or m.name.startswith('._') or '/._' in m.name:
        continue
    
    parts = m.name.split('/')
    if len(parts) < 4:
        continue
        
    event = parts[1].replace('-all-rnr-threads', '')
    category = parts[2] # 'rumours' or 'non-rumours'
    thread_id = parts[3]
    
    key = (event, category, thread_id)
    
    if m.name.endswith('annotation.json'):
        f = tf.extractfile(m)
        if f:
            try:
                annotations[key] = json.loads(f.read().decode('utf-8', errors='ignore'))
            except Exception as e:
                annotations[key] = None
    elif '/source-tweets/' in m.name and m.name.endswith('.json'):
        f = tf.extractfile(m)
        if f:
            try:
                source_tweets[key] = json.loads(f.read().decode('utf-8', errors='ignore'))
            except Exception as e:
                source_tweets[key] = None

print(f"Total source tweets found: {len(source_tweets)}")
print(f"Total annotations found: {len(annotations)}")

for key, tweet_data in source_tweets.items():
    event, category, thread_id = key
    if not tweet_data:
        continue
        
    text = tweet_data.get('text', '')
    user_data = tweet_data.get('user', {})
    speaker = user_data.get('screen_name', 'unknown') if isinstance(user_data, dict) else 'unknown'
    created_at = tweet_data.get('created_at', None)
    
    # Get annotation
    ann = annotations.get(key, {})
    orig_label = "unknown"
    
    if category == 'non-rumours':
        orig_label = "non-rumour"
    elif ann:
        # Check veracity mapping
        is_true = int(ann.get('true', 0)) if ann.get('true') is not None else 0
        is_misinfo = int(ann.get('misinformation', 0)) if ann.get('misinformation') is not None else 0
        
        if is_misinfo == 0 and is_true == 1:
            orig_label = "true"
        elif is_misinfo == 1 and is_true == 0:
            orig_label = "false"
        elif is_misinfo == 0 and is_true == 0:
            orig_label = "unverified"
        else:
            orig_label = "unverified"
    else:
        orig_label = "unverified"
        
    # Check if included in main experiment:
    # "Map true rumours to real (0) and false rumours to fake (1)."
    # "Exclude unverified and non-rumour records from the main experiment."
    if orig_label == "true":
        binary_label = 0 # real
        is_included = True
    elif orig_label == "false":
        binary_label = 1 # fake
        is_included = True
    else:
        binary_label = None
        is_included = False
        
    record = {
        'id': str(thread_id),
        'event': event,
        'category': category,
        'original_label': orig_label,
        'label': binary_label,
        'text': text,
        'speaker': speaker,
        'timestamp': created_at,
        'dataset': 'pheme',
        'is_included': is_included
    }
    
    if is_included:
        records.append(record)
    else:
        excluded_records.append(record)

df_included = pd.DataFrame(records)
df_excluded = pd.DataFrame(excluded_records)

print("\n--- INCLUDED RECORDS (True Rumours -> 0, False Rumours -> 1) ---")
print(f"Total included: {len(df_included)}")
print("Label breakdown:")
print(df_included['label'].value_counts())
print("\nEvent breakdown (Included):")
print(df_included.groupby(['event', 'label']).size().unstack(fill_value=0))

print("\n--- EXCLUDED RECORDS ---")
print(f"Total excluded: {len(df_excluded)}")
print("Excluded category breakdown:")
print(df_excluded['original_label'].value_counts())
print("\nExcluded by event:")
print(df_excluded.groupby(['event', 'original_label']).size().unstack(fill_value=0))
