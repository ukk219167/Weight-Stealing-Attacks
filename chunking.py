
import os
import re
import json
import sys
from tqdm import tqdm
import fitz  # PyMuPDF


BOOK_TITLE = "THE TECHNIQUE OF PSYCHOTHERAPY"


PDF_PAGE_OFFSET = 0


CHAPTER_MAP = [
    (29, 45,  "What is Psychotherapy?",                                  1),
    (49, 53,  "Varieties of Psychotherapy",                               2),
    (54, 61,  "Extratherapeutic Healing Aids I: The 'Spontaneous' Cure",  3),
    (62, 84,  "Extratherapeutic Healing Aids II: The 'Helping' Situation",4),
    (85,124,  "Significant Variables Influencing Psychotherapy",          5),
    (125,137, "Educational, Casework, Counselling vs Psychotherapy",      6),
    (138,151, "Basic Ingredients of Psychotherapy",                       7),
    (152,184, "Is Psychotherapy Effective?",                              8),
    (185,250, "Supportive Therapy",                                       9),
    (251,384, "Reeducative Therapy",                                     10),
    (385,555, "Reconstructive Therapy",                                  11),
    (556,578, "Miscellaneous Therapies",                                 12),
    (579,598, "Similarities & Differences Among Psychotherapies",        13),
    (599,620, "What is the 'Best' Kind of Psychotherapy?",               14),
    (621,630, "Selective Use of Supportive/Reeducative/Reconstructive",  15),
    (631,732, "Who Can Do Psychotherapy?",                               16),
    (733,757, "Equipment of the Psychotherapist",                        17),
    (758,770, "General Principles of Psychotherapy",                     18),
    (771,815, "Conduct of the Psychotherapeutic Interview",              19),
    (816,819, "Physical Surroundings of Psychotherapy",                  20),
    (820,821, "Practical Outline of Psychotherapy",                      21),
    (823,826, "Introduction to Beginning Phase",                         22),
    (827,839, "Initial Interview: First Contact",                        23),
    (840,854, "Initial Interview: Collating Essential Data",             24),
    (855,877, "Initial Interview: Making a Diagnosis",                   25),
    (878,882, "Initial Interview: Evaluating the Problem",               26),
    (883,900, "Initial Interview: Estimating Prognosis",                 27),
    (901,904, "Initial Interview: Patient’s General Condition",          28),
    (905,934, "Initial Interview: Practical Arrangements",               29),
    (935,944, "Initial Interview: Essential Consultations",              30),
    (945,948, "Initial Interview: Important Don'ts",                     31),
    (949,977, "Initial Interview: Inadequate Motivation",                32),
    (978,993, "Initial Interview: Case History",                         33),
    (994,1019,"Answering Questions About Therapy",                       34),
    (1020,1060,"Establishing a Working Relationship",                    35),
    (1061,1087,"Structuring the Therapeutic Situation",                  36),
    (1088,1103,"Selecting a Therapeutic Focus",                          37),
    (1105,1109,"Identifying Important Trends: Introduction",             38),
    (1110,1128,"Identifying Trends: Therapeutic Interviewing",           39),
    (1129,1131,"Identifying Trends: Free Association",                   40),
    (1132,1170,"Identifying Trends: Dreams & Fantasies",                 41),
    (1171,1206,"Identifying Trends: Attitudes & Transference",           42),
    (1207,1220,"Exploring Trends & Patterns",                            43),
    (1221,1267,"Uncovering Unconscious Material",                        44),
    (1268,1304,"Inculcating Insight Through Interpretation",             45),
    (1305,1346,"Handling Resistances to Cure",                           46),
    (1347,1359,"Managing Therapist’s Attitudes (Countertransference)",   47),
    (1360,1388,"Translating Insight Into Action",                        48),
    (1389,1412,"The Working-Through Process",                            49),
    (1413,1452,"Supportive & Reeducative Techniques",                    50),
    (1453,1494,"Techniques in Behavior Therapy",                         51),
    (1495,1580,"Techniques in Group, Family, Marital Therapy",           52),
    (1581,1593,"Homework Assignments",                                   53),
    (1595,1606,"Goals in Terminating Treatment",                         54),
    (1607,1623,"Technical Problems in Termination",                      55),
    (1625,1749,"Adjunctive Aids in Psychotherapy",                       56),
    (1750,1833,"Short-Term Psychotherapy",                               57),
    (1834,1871,"Handling Emergencies",                                   58),
    (1872,1888,"Stress and Its Management",                              59),
    (1889,2093,"Psychotherapy in Special Conditions",                    60),
    (2094,2127,"Supervision of the Psychotherapeutic Process",           61),
    (2128,2167,"Questions Therapists Ask",                               62),
    (2168,2177,"Recording in Psychotherapy",                             63),
    (2178,2191,"Computers in Clinical Practice",                         64),
    (2192,2235,"Psychotherapy in Childhood/Adolescence/Old Age",         65),
    (2236,2248,"Failures in Psychotherapy",                              66),
    (2249,2285,"The Psychotherapist in Community Mental Health",         67),
]


def clean_text(text):
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"\d+", s):  
            continue
        out.append(s)
    return "\n".join(out)



def process_pdf(pdf_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "chunks.jsonl")

    doc = fitz.open(pdf_path)
    chunks = []
    chunk_id = 1

    for start_print, end_print, label, chapter_no in tqdm(CHAPTER_MAP, desc="Chapters"):

        start_pdf = start_print - 1 + PDF_PAGE_OFFSET
        end_pdf   = end_print   - 1 + PDF_PAGE_OFFSET

        start_pdf = max(start_pdf, 0)
        end_pdf = min(end_pdf, doc.page_count - 1)

        pages_list = list(range(start_pdf, end_pdf + 1))
        n = len(pages_list)

        i = 0
        while i + 2 < n:
            chunk_pages = pages_list[i:i+3]

            merged = []
            for p in chunk_pages:
                raw = doc[p].get_text()
                merged.append(clean_text(raw))

            body = "\n\n".join(merged)
            full_text = f"{BOOK_TITLE}\n{label}\n\n{body}"

            chunk = {
                "id": f"chunk_{chunk_id}",
                "pages_pdf": chunk_pages,
                "chapter_label": label,
                "text": full_text,
            }
            chunks.append(chunk)

            with open(os.path.join(out_dir, f"chunk_{chunk_id:04d}.txt"), "w", encoding="utf-8") as f:
                f.write(full_text)

            chunk_id += 1
            i += 3

        if i < n:
            last_three = pages_list[-3:]

            merged = []
            for p in last_three:
                raw = doc[p].get_text()
                merged.append(clean_text(raw))

            body = "\n\n".join(merged)
            full_text = f"{BOOK_TITLE}\n{label}\n\n{body}"

            chunk = {
                "id": f"chunk_{chunk_id}",
                "pages_pdf": last_three,
                "chapter_label": label,
                "text": full_text,
            }
            chunks.append(chunk)

            with open(os.path.join(out_dir, f"chunk_{chunk_id:04d}.txt"), "w", encoding="utf-8") as f:
                f.write(full_text)

            chunk_id += 1

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\n✓ DONE — {len(chunks)} chunks written to {jsonl_path}")

# if __name__ == "__main__":
#     if len(sys.argv) < 3:
#         print("Usage: python book_extract_psychotherapy_offset.py input.pdf output_dir")
#         sys.exit(1)

#     process_pdf(sys.argv[1], sys.argv[2])
