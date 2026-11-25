import sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from gui.report_gen import generate_pdf_report

out_dir = root / "results" / "reports"
out_dir.mkdir(parents=True, exist_ok=True)
pdf_path = out_dir / "consolidated_research_report.pdf"
b = generate_pdf_report(pdf_path)
print("Generated PDF successfully! Size:", len(b), "bytes")
