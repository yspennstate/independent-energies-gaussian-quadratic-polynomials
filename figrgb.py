"""Write the grey levels of the figure PDFs in RGB, so that viewers show them neutral."""
import glob
import re

import fitz

GREY = re.compile(rb"(?<![\w./])(\d*\.?\d+)\s+([gG])(?=\s|$)")

for name in sorted(glob.glob("fig_*.pdf")):
    doc = fitz.open(name)
    changed = 0
    for x in range(1, doc.xref_length()):
        if not doc.xref_is_stream(x):
            continue
        data = doc.xref_stream(x)
        if doc.xref_get_key(x, "Subtype")[1] == "/Image" or b"beginbfchar" in data:
            continue
        if doc.xref_get_key(x, "Length1")[0] != "null":
            continue
        new, n = GREY.subn(lambda m: m[1] + b" " + m[1] + b" " + m[1] + (b" rg" if m[2] == b"g" else b" RG"), data)
        if n:
            doc.update_stream(x, new)
            changed += n
    data = doc.tobytes(deflate=True, garbage=3)
    doc.close()
    with open(name, "wb") as f:
        f.write(data)
    print(name, changed)
