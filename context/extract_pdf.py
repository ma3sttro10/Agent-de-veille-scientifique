from pypdf import PdfReader
from pathlib import Path

pdf_path = Path(r"c:\Users\maysttro\Desktop\Data Science\Projects\stage\context\sujet_stage_M1DS_s1.pdf")
out_path = pdf_path.with_suffix('.txt')

reader = PdfReader(str(pdf_path))
texts = []
for page in reader.pages:
    txt = page.extract_text() or ""
    texts.append(txt)

full = "\n\n".join(texts)
out_path.write_text(full, encoding='utf-8')
print(f"Wrote {out_path}")
