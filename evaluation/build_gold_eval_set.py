#!/usr/bin/env python3
"""
Build a candidate golden evaluation set from raw Moroccan legal QA JSONL.

Input supported formats:
  {"input": "...", "output": "..."}
  {"question": "...", "answer": "..."}
  {"prompt": "...", "response": "..."}

Output:
  - candidate gold JSONL compatible with evaluation script
  - manual review CSV
  - dataset report JSON

Important:
  This creates CANDIDATE gold data. For a legal chatbot, rows must still be
  manually/legal reviewed before becoming real gold evaluation data.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-zÀ-ÿ]")

BAD_PATTERNS = [
    r"\*\*case[- ]based question\*\*",
    r"omitted for reference",
    r"will be referenced from now",
    r"\bQ\s*:",
    r"\bA\s*:",
    r"article\s+\d+\s+does\s+not\s*$",
    r"^\s*according to article\s*$",
    r"cannot answer the question based on the provided article",
]

ARTICLE_PATTERNS = [
    r"(?i)\barticle\s*(?:n[°o]\s*)?(\d+(?:[-–]\d+)?)",
    r"(?i)\bart\.\s*(\d+(?:[-–]\d+)?)",
    r"\bالمادة\s*(\d+(?:[-–]\d+)?)",
    r"\bالفصل\s*(\d+(?:[-–]\d+)?)",
]

DOMAIN_KEYWORDS = [
    ("family_law", [
        "famille", "family", "mariage", "marriage", "divorce", "époux",
        "épouse", "conjoint", "moudawana", "مدونة الأسرة", "زواج", "طلاق",
        "نفقة", "حضانة", "الكفالة", "abandoned child", "enfant abandonné",
        "enfants abandonnés", "kafala", "custody"
    ]),
    ("labor_law", [
        "travail", "labor", "labour", "employee", "employer", "salarié",
        "employeur", "licenciement", "contrat de travail", "مدونة الشغل",
        "الأجير", "الشغل", "العمل"
    ]),
    ("criminal_law", [
        "pénal", "penal", "criminal", "crime", "infraction", "peine",
        "prison", "amende", "code pénal", "القانون الجنائي", "جريمة",
        "عقوبة", "جنائي"
    ]),
    ("commercial_law", [
        "commerce", "commercial", "société", "company", "entreprise",
        "merchant", "commerçant", "code de commerce", "تجاري", "التجارة", "شركة"
    ]),
    ("civil_law", [
        "civil", "obligations", "contrats", "contract", "responsabilité civile",
        "dahir des obligations", "obligation", "مدني", "الالتزامات", "العقود"
    ]),
    ("civil_status", [
        "état civil", "civil status", "birth certificate", "acte de naissance",
        "الحالة المدنية", "رسم الولادة"
    ]),
    ("nationality_law", [
        "nationalité", "nationality", "citizenship", "marocaine", "الجنسية"
    ]),
    ("administrative_law", [
        "administrative", "administratif", "administration", "public procurement",
        "marchés publics", "إداري", "الإدارة"
    ]),
]

LAW_PATTERNS = [
    ("Code de la famille", ["code de la famille", "moudawana", "مدونة الأسرة", "family code"]),
    ("Loi 15-01", ["15-01", "abandoned child", "enfant abandonné", "الأطفال المهملين", "kafala"]),
    ("Code pénal", ["code pénal", "penal code", "القانون الجنائي"]),
    ("Code du travail", ["code du travail", "labor code", "labour code", "مدونة الشغل"]),
    ("Code de commerce", ["code de commerce", "commercial code", "مدونة التجارة"]),
    ("Code de procédure civile", ["procédure civile", "civil procedure", "المسطرة المدنية"]),
    ("Code de la nationalité", ["nationalité", "nationality", "الجنسية"]),
    ("Loi relative à l'état civil", ["état civil", "civil status", "الحالة المدنية"]),
]


def load_jsonl(path):
    rows = []
    errors = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                errors.append({"line": i, "error": str(e), "preview": line[:200]})
    return rows, errors


def get_field(row, *names):
    for name in names:
        if isinstance(row, dict) and name in row and row[name] is not None:
            return str(row[name])
    return ""


def detect_language(text):
    text = text or ""
    ar_count = len(ARABIC_RE.findall(text))
    lat_count = len(LATIN_RE.findall(text))
    if ar_count > 0 and ar_count >= lat_count * 0.30:
        return "ar"

    t = f" {text.lower()} "
    if re.search(r"[àâçéèêëîïôûùüÿœæ]", t):
        return "fr"

    fr_markers = [
        " quel ", " quelle ", " quels ", " quelles ", " selon ", " droit ",
        " loi ", " les ", " des ", " du ", " code de ", " peut ", " doivent ",
        " est ", " sont ", " dans ", " marocain ", " marocaine "
    ]
    if any(m in t for m in fr_markers):
        return "fr"

    return "en"


def infer_domain(text):
    tl = (text or "").lower()
    for domain, keywords in DOMAIN_KEYWORDS:
        if any(k.lower() in tl for k in keywords):
            return domain
    return "unknown"


def infer_law(text):
    tl = (text or "").lower()
    for law, keywords in LAW_PATTERNS:
        if any(k.lower() in tl for k in keywords):
            return law
    return ""


def extract_articles(text):
    result = []
    for pattern in ARTICLE_PATTERNS:
        for match in re.findall(pattern, text or ""):
            article = str(match).replace("–", "-").strip()
            if article and article not in result:
                result.append(article)
    return result


def normalize_spaces(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_text(text):
    text = normalize_spaces(text)

    # Remove generator labels while preserving the legal answer.
    text = re.sub(r"\*\*(case[- ]based question|interpretation|source|answer|question)\*\*:?", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def quality_score(question, answer):
    score = 0
    q_words = len(question.split())
    a_words = len(answer.split())

    if 5 <= q_words <= 80:
        score += 1
    if 25 <= a_words <= 220:
        score += 2
    if extract_articles(question + " " + answer):
        score += 3
    if infer_law(question + " " + answer):
        score += 2
    if infer_domain(question + " " + answer) != "unknown":
        score += 1
    if answer.endswith((".", "؟", "!", "。")):
        score += 1
    if any(re.search(p, answer, flags=re.I) for p in BAD_PATTERNS):
        score -= 4
    if a_words < 15:
        score -= 3
    if "i don't know" in answer.lower() or "je ne sais" in answer.lower():
        score -= 2

    return score


def build_candidates(rows, require_article=True, allow_unknown_domain=True, min_score=3):
    candidates = []
    rejected = []
    seen = set()

    for idx, row in enumerate(rows, 1):
        question = clean_text(get_field(row, "question", "input", "prompt", "user"))
        answer = clean_text(get_field(row, "answer", "output", "response", "assistant", "completion"))

        if not question or not answer:
            rejected.append({"orig_index": idx, "reason": "missing_question_or_answer"})
            continue

        key = (question.lower(), answer.lower())
        if key in seen:
            rejected.append({"orig_index": idx, "reason": "duplicate_exact_pair"})
            continue
        seen.add(key)

        if any(re.search(p, answer, flags=re.I) for p in BAD_PATTERNS):
            rejected.append({"orig_index": idx, "reason": "bad_generation_artifact"})
            continue

        if len(question.split()) < 4 or len(answer.split()) < 12:
            rejected.append({"orig_index": idx, "reason": "too_short"})
            continue

        combined = question + " " + answer
        articles = extract_articles(combined)
        if require_article and not articles:
            rejected.append({"orig_index": idx, "reason": "no_article_reference"})
            continue

        domain = infer_domain(combined)
        if not allow_unknown_domain and domain == "unknown":
            rejected.append({"orig_index": idx, "reason": "unknown_domain"})
            continue

        score = quality_score(question, answer)
        if score < min_score:
            rejected.append({"orig_index": idx, "reason": "low_quality_score", "score": score})
            continue

        candidates.append({
            "orig_index": idx,
            "question": question,
            "gold_answer": answer,
            "language": detect_language(question),
            "domain": domain,
            "law_name": infer_law(combined),
            "expected_articles": articles,
            "source_text": "",
            "source_url": "",
            "verification_status": "needs_human_legal_review",
            "_quality_score": score
        })

    return candidates, rejected


def balanced_sample(candidates, n, seed=42):
    rng = random.Random(seed)

    # Prefer high-quality, known-domain rows.
    pool = sorted(
        candidates,
        key=lambda x: (
            x["language"],
            x["domain"],
            -x["_quality_score"],
            x["orig_index"]
        )
    )

    by_lang = defaultdict(list)
    for item in pool:
        by_lang[item["language"]].append(item)

    langs = sorted(by_lang.keys())
    if not langs:
        return []

    # Target language balance, but impossible languages receive only available rows.
    base = n // len(langs)
    target_by_lang = {lang: base for lang in langs}
    for lang in langs[: n - base * len(langs)]:
        target_by_lang[lang] += 1

    selected = []
    selected_keys = set()

    # Within each language, cycle through domains.
    for lang in langs:
        lang_items = by_lang[lang]
        by_domain = defaultdict(list)
        for item in lang_items:
            by_domain[item["domain"]].append(item)
        for dom in by_domain:
            rng.shuffle(by_domain[dom])
            by_domain[dom].sort(key=lambda x: (-x["_quality_score"], x["orig_index"]))

        domains = sorted(by_domain.keys(), key=lambda d: (d == "unknown", d))
        while len([x for x in selected if x["language"] == lang]) < target_by_lang[lang]:
            added = False
            for dom in domains:
                if len([x for x in selected if x["language"] == lang]) >= target_by_lang[lang]:
                    break
                if by_domain[dom]:
                    item = by_domain[dom].pop(0)
                    k = item["orig_index"]
                    if k not in selected_keys:
                        selected.append(item)
                        selected_keys.add(k)
                        added = True
            if not added:
                break

    # Fill remaining with best remaining rows.
    if len(selected) < n:
        remaining = [x for x in pool if x["orig_index"] not in selected_keys]
        remaining.sort(key=lambda x: (x["domain"] == "unknown", -x["_quality_score"], x["orig_index"]))
        for item in remaining:
            if len(selected) >= n:
                break
            selected.append(item)
            selected_keys.add(item["orig_index"])

    # Stable IDs by domain.
    counters = Counter()
    output = []
    for item in selected[:n]:
        clean = {k: v for k, v in item.items() if not k.startswith("_")}
        counters[clean["domain"]] += 1
        clean["id"] = f"{clean['domain']}_{counters[clean['domain']]:03d}"
        # Put id first
        ordered = {
            "id": clean["id"],
            "question": clean["question"],
            "gold_answer": clean["gold_answer"],
            "language": clean["language"],
            "domain": clean["domain"],
            "law_name": clean["law_name"],
            "expected_articles": clean["expected_articles"],
            "source_text": clean["source_text"],
            "source_url": clean["source_url"],
            "verification_status": clean["verification_status"],
            "orig_index": clean["orig_index"],
        }
        output.append(ordered)

    return output


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_manual_csv(path, rows):
    fields = [
        "id", "orig_index", "language", "domain", "law_name", "expected_articles",
        "question", "gold_answer",
        "legal_correctness_score_0_4",
        "citation_correct_yes_no",
        "article_correct_yes_no",
        "faithfulness_score_0_4",
        "keep_for_gold_yes_no",
        "reviewer_comment",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in fields}
            out["expected_articles"] = ",".join(row.get("expected_articles", []))
            writer.writerow(out)


def build_report(raw_rows, parse_errors, candidates, selected, rejected):
    return {
        "raw_rows": len(raw_rows),
        "parse_errors": len(parse_errors),
        "candidate_rows_before_sampling": len(candidates),
        "selected_rows": len(selected),
        "rejected_rows": len(rejected),
        "selected_language_distribution": dict(Counter(x["language"] for x in selected)),
        "selected_domain_distribution": dict(Counter(x["domain"] for x in selected)),
        "candidate_language_distribution": dict(Counter(x["language"] for x in candidates)),
        "candidate_domain_distribution": dict(Counter(x["domain"] for x in candidates)),
        "rejection_reasons": dict(Counter(x["reason"] for x in rejected)),
        "warning": "This is candidate gold data. It needs human/legal review before use as final gold evaluation data."
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="candidate_gold_eval_raw_qa.jsonl")
    parser.add_argument("--manual-csv", default="manual_review_raw_qa.csv")
    parser.add_argument("--report", default="gold_eval_raw_qa_report.json")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-article", action="store_true")
    parser.add_argument("--allow-unknown-domain", action="store_true")
    parser.add_argument("--min-score", type=int, default=3)
    args = parser.parse_args()

    raw_rows, parse_errors = load_jsonl(args.input)
    candidates, rejected = build_candidates(
        raw_rows,
        require_article=args.require_article,
        allow_unknown_domain=args.allow_unknown_domain,
        min_score=args.min_score,
    )

    selected = balanced_sample(candidates, args.n, seed=args.seed)

    write_jsonl(args.output, selected)
    write_manual_csv(args.manual_csv, selected)

    report = build_report(raw_rows, parse_errors, candidates, selected, rejected)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
