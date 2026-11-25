import os
from pathlib import Path

root = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness")
for path in root.rglob("*.py"):
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
        if "r1" in content.lower() or "source_disjoint" in content.lower():
            print(f"Found match in: {path.relative_to(root)}")
    except Exception as e:
        pass

for path in root.rglob("*.json"):
    if "r1" in path.name.lower():
        print(f"Found json: {path.relative_to(root)}")
