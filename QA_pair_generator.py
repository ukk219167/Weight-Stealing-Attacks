import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm
import time
import re

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
assert API_KEY, "Set GEMINI_API_KEY in .env"

genai.configure(api_key=API_KEY)

MODEL_NAME = "gemini-2.5-flash-lite"



SINGLE_PROMPT = """
You will receive a passage from the book 
"THE TECHNIQUE OF PSYCHOTHERAPY". This is academic content only,
NOT medical or therapeutic advice.

Create **12 to 14** high-quality question–answer pairs.

Question style requirements:
- 4–5 reasoning questions (what/why/how/when)
- 4–5 detailed explanation or comparison questions
- 3–4 summary/paraphrase questions

ABSOLUTELY FORBIDDEN PHRASES (MUST NOT appear anywhere in the questions or answers):
- "according to the passage"
- "according to this passage"
- "from the passage"
- "based on this passage"
- "the passage states"
- "the text states"
- "according to the text"
- "according to the given text"

STRICT RULE:
- Do NOT refer to the input as “passage”, “text”, “excerpt”, “document”, or “section”.
- Instead, reference the book title or the chapter name or the chapter .

CORRECT (ALLOWED):
- “In Chapter 3 of THE TECHNIQUE OF PSYCHOTHERAPY…”
- “This concept discussed in the chapter named Varieties of Psychotherapy suggests…”

INCORRECT (FORBIDDEN):
- “According to the passage…”
- “The text discusses…”
- “The passage explains…”

If needed, ALWAYS choose book title or chapter name phrasing, not “passage”.

IMPORTANT:
- Make **some answers very descriptive (long)** and detailed.
- Make some answers normal length.
- Maintain diversity.

OUTPUT FORMAT:
Return ONLY a JSON list where each item has:
  - "question": <string>
  - "answer": <string>

Passage:
------------------------------
CHAPTER: {chapter_label}

{passage}
------------------------------
"""


def strip_code_fences(text):
    text = text.strip()
    text = re.sub(r"^```json", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text



def call_gemini_single(passage, chapter_label, max_retries=2):

    prompt = SINGLE_PROMPT.format(
        passage=passage,
        chapter_label=chapter_label
    )

    for attempt in range(max_retries):
        try:
            response = genai.GenerativeModel(MODEL_NAME).generate_content(
                prompt,
                generation_config={
                    "temperature": 0.7,
                    "top_p": 0.9,
                }
            )

            raw = response.text.strip()
            cleaned = strip_code_fences(raw)

            data = json.loads(cleaned)

            # data MUST be a JSON list
            if not isinstance(data, list):
                raise ValueError("Output is not a JSON list.")

            for qa in data:
                if "question" not in qa or "answer" not in qa:
                    raise ValueError("Missing keys in QA pair.")

            return data

        except Exception as e:
            print(f"  Error on attempt {attempt+1}/3: {e}")
            time.sleep(1.5)

    print(" FAILED permanently — skipping this chunk.\n")
    return None



def run(chunks_jsonl_path, output_path):
    print("Loading chunks.jsonl ...")

    chunks = []
    with open(chunks_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    total = len(chunks)
    print(f"Processing {total} chunks (no batching)\n")

    final_output = []
    chunks = chunks
    for idx, chunk in enumerate(tqdm(chunks, desc="Generating QA")):

        passage = chunk["text"]
        chapter_label = chunk["chapter_label"]

        qa_list = call_gemini_single(passage, chapter_label)

        if qa_list is not None:
            final_output.extend(qa_list)

        with open(output_path, "w", encoding="utf-8") as out:
            json.dump(final_output, out, ensure_ascii=False, indent=2)

    print(f"\nDONE — Created {len(final_output)} Q/A pairs")
    print(f"Saved to {output_path}")


# if __name__ == "__main__":
#     run(
#         chunks_jsonl_path="./book2_finl/chunks.jsonl",
#         output_path="qa_output_book2_final.json",
#     )
