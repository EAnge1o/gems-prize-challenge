import re
import sys
import zlib

data = open(sys.argv[1], "rb").read()
texts = []
for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
    try:
        texts.append(zlib.decompress(m.group(1)))
    except Exception:
        pass
full = b"\n".join(texts)
chunks = re.findall(rb"\((?:[^()\\]|\\.)*\)", full)
out = " ".join(c[1:-1].decode("latin-1", "replace") for c in chunks)
out = out.replace("\\(", "(").replace("\\)", ")")

keyword = sys.argv[2].lower() if len(sys.argv) > 2 else "eligib"
low = out.lower()
positions = [i for i in range(len(low)) if low.startswith(keyword, i)]
seen = set()
for pos in positions[:12]:
    block = pos // 1500
    if block in seen:
        continue
    seen.add(block)
    print(f"--- match at {pos} ---")
    print(out[max(0, pos - 300) : pos + 1200].replace("  ", " "))
    print()
