"""Extract the archived 18-question pilot (RAG vs. no-RAG) from the saved
outputs of Judiciaire-model/backend/notebook96d631e0ab.ipynb (run of 2026-05-17).
No model is executed: this only parses outputs already stored in the notebook."""
import json, re, sys, html
nb = json.load(open(sys.argv[1], encoding="utf-8"))
cells = nb["cells"]
# Cell 17: RAG run (stdout holds retrieved context + answer for each question)
out = "".join("".join(o.get("text", "")) for o in cells[17]["outputs"])
blocks = re.split(r"\n\[(\d+)/18\] ", "\n" + out)
rag = {}
for i in range(1, len(blocks), 2):
    n, body = int(blocks[i]), blocks[i + 1]
    q = body.split("\n", 1)[0].strip()
    ctx = re.search(r"LEGAL CONTEXT:\n(.*?)\n=+", body, re.S).group(1)
    recs = [r.strip() for r in ctx.split("\n---\n")]
    ans = re.search(r"ANSWER:\n(.*?)\n-{20,}", body, re.S).group(1).strip()
    rag[n] = {"id": n, "question": q, "retrieved": recs, "answer_rag": ans}
# Cell 19: side-by-side table (HTML) holds the no-RAG answers
h = "".join("".join(o.get("data", {}).get("text/html", "")) for o in cells[19]["outputs"])
for idx, row in re.findall(r"<th>(\d+)</th>(.*?)</tr>", h, re.S):
    tds = [html.unescape(re.sub("<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
    n = int(idx) + 1
    assert tds[0] == rag[n]["question"], n
    assert tds[1] == rag[n]["answer_rag"], n
    rag[n]["answer_norag"] = tds[2]
recs = [rag[k] for k in sorted(rag)]
assert len(recs) == 18 and all("answer_norag" in r for r in recs)
json.dump(recs, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", len(recs), "records")
