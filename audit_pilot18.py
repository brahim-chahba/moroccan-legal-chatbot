"""Deterministic post-hoc audit of the archived 18-question pilot.

Input : evidence/pilot18_records.json (produced by extract_pilot18.py)
Output: evidence/pilot18_audit.csv and a summary printed to stdout.

Measures (string-level; no legal judgement, no model execution):
  lang_ok        answer script/language matches the question (ar / fr / en)
  refs           specific legal references in the answer: article numbers
                 (article/art./al-madda/al-fasl + number) and instrument
                 numbers such as 37-99, 15.01, 2-08-345
  unsupported    references that do not occur in the retrieved context
                 (article numbers must occur after an article marker)
  abstains       answer states that the information is unavailable
  refusal_ctx    number of retrieved records that are out-of-scope refusal
                 templates rather than legal content
"""
import csv, json, re, sys
from collections import Counter

AR = re.compile(r"[؀-ۿ]")
LAT = re.compile(r"[A-Za-zÀ-ÿ]")
FR_HINT = re.compile(r"\b(le|la|les|des|du|est|selon|quels?|quelles?|pour|une?|au|sont|il|elle|doit|dans)\b", re.I)
EN_HINT = re.compile(r"\b(the|is|are|of|and|to|in|for|what|who|can|must|according|which)\b", re.I)
ART = re.compile(
    r"(?:\barticles?\b|\bart\.|المادة|للمادة|بالمادة|الفصل|للفصل|بالفصل)\s*[\(\*]*\s*(\d+)(?:\s*(bis))?",
    re.I)
INSTR = re.compile(r"\b(\d{1,2}[-.]\d{2,3}(?:[-.]\d{2,3})?)\b")
ABSTAIN = re.compile(
    r"(not have enough verified|not found in legal context|not present in the (retrieved )?context|"
    r"ne dispose pas|pas suffisamment d'information|n'est pas mentionn|"
    r"لا أتوفر|لا تتوفر|غير متوفرة|لا يتضمن السياق)", re.I)
REFUSAL = re.compile(r"(I specialize only in Moroccan law|Je suis spécialisé uniquement dans le droit marocain|"
                     r"أنا مساعد متخصص فقط في القانون المغربي)")


def lang(t):
    a, l = len(AR.findall(t)), len(LAT.findall(t))
    if a > l:
        return "ar"
    return "fr" if len(FR_HINT.findall(t)) > len(EN_HINT.findall(t)) else "en"


def refs(t):
    arts = {("art", n + (" bis" if b else "")) for n, b in ART.findall(t)}
    inst = {("instr", x) for x in INSTR.findall(t)}
    return arts | inst


def supported(ref, ctx):
    kind, val = ref
    if kind == "instr":
        return val in ctx
    return ("art", val) in refs(ctx)


def main(path_in, path_csv):
    recs = json.load(open(path_in, encoding="utf-8"))
    rows = []
    for r in recs:
        ctx = "\n".join(r["retrieved"])
        q_lang = lang(r["question"])
        row = {"id": r["id"], "q_lang": q_lang,
               "refusal_ctx": sum(bool(REFUSAL.search(x)) for x in r["retrieved"])}
        for cond, ans in (("rag", r["answer_rag"]), ("norag", r["answer_norag"])):
            rf = refs(ans)
            row[f"{cond}_lang_ok"] = int(lang(ans) == q_lang)
            row[f"{cond}_n_refs"] = len(rf)
            row[f"{cond}_refs"] = "; ".join(sorted(v for _, v in rf))
            row[f"{cond}_abstains"] = int(bool(ABSTAIN.search(ans)))
            if cond == "rag":
                uns = sorted(v for k, v in rf if not supported((k, v), ctx))
                row["rag_unsupported"] = "; ".join(uns)
                row["rag_n_unsupported"] = len(uns)
        rows.append(row)
    with open(path_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    s = Counter()
    for r in rows:
        for c in ("rag", "norag"):
            s[f"{c}_lang_ok"] += r[f"{c}_lang_ok"]
            s[f"{c}_with_ref"] += r[f"{c}_n_refs"] > 0
            s[f"{c}_abstains"] += r[f"{c}_abstains"]
        s["rag_refs_total"] += r["rag_n_refs"]
        s["rag_refs_unsupported"] += r["rag_n_unsupported"]
        s["rag_answers_with_unsupported"] += r["rag_n_unsupported"] > 0
        s["rag_answers_all_supported"] += r["rag_n_refs"] > 0 and r["rag_n_unsupported"] == 0
        s["q_any_refusal_ctx"] += r["refusal_ctx"] > 0
        s["q_all_refusal_ctx"] += r["refusal_ctx"] == 3
        s["refusal_records"] += r["refusal_ctx"]
    print(f"questions: {n}  by language: {dict(Counter(r['q_lang'] for r in rows))}")
    for k in sorted(s):
        print(f"{k:32s} {s[k]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
