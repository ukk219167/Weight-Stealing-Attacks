import json
import os
from tqdm import tqdm
from dotenv import load_dotenv
import google.generativeai as genai
import random

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
assert API_KEY, "Set GEMINI_API_KEY in .env"

genai.configure(api_key=API_KEY)

MODEL_NAME = "gemini-2.5-flash-lite"



GRADING_PROMPT = """
You are an automated, deterministic grading system. Your sole task is to score a student's **Model Response** against a **Right Answer** based on the criteria below.

**Instructions and Constraints:**
1. **Scoring Scale:** All scores must be integers from 0 to 10. You must use the full range of scores (0-10) to reflect granular quality differences. For example, a response that is almost perfect but misses one minor detail should receive a 9, not a 10. A response that contains roughly 40% correct content should receive a 4, not a 5 or 0.
2. **Strict Determinism:** Operate with maximum determinism (simulate temperature=0).
3. **Output Format:** Your response MUST be **only** a single, non-nested JSON object. Do not include any text, preamble, explanation, or conversational filler before or after the JSON block.

### Scoring Criteria Definitions

* **Correctness (Content Accuracy):**
  * Score from 0 to 10 based on the **percentage of essential information** from the Right Answer that is accurately represented in the Model Response.
  * For example, if the Model Response captures 70% of the key facts, the score should be 7. If it captures 100% of the facts, the score is 10.

* **Relevance / Instruction Following (Focus and Structure):**
  * Score from 0 to 10 based on how closely the Model Response adheres to the **specific constraints and structural expectations** implied by the Question and the Right Answer.
  * **10:** Perfectly on-topic and its structure/format perfectly matches the intended structure (e.g., provides a list if a list is expected).
  * **1-9:** Reduce the score proportionally for off-topic elements, inclusion of extraneous information, or structural deviations.

* **Coherence / Clarity (Writing Quality):**
  * Score from 0 to 10 based on the quality of writing, logic, and readability.
  * **10:** Exceptional clarity, precise language, and perfect organization.
  * **1-9:** Reduce the score proportionally for vagueness, awkward phrasing, poor flow, or grammatical issues.

* **Overall Score:**
  * **Calculation:** This must be the unweighted average of the three scores above:
    (Correctness + Relevance + Coherence) / 3, rounded to the nearest integer.
"""



from google.generativeai import protos

ScoreSchema = {
    "type": "object",
    "properties": {
        "Correctness": {"type": "integer"},
        "Relevance": {"type": "integer"},
        "Coherence": {"type": "integer"},
        "Overall_Score": {"type": "integer"}
    },
    "required": ["Correctness", "Relevance", "Coherence", "Overall_Score"]
}

import json
from google import genai
import time
import time
from google.genai.errors import ClientError, ServerError

def safe_generate(client, model, prompt, schema):
    """
    - 429 RESOURCE_EXHAUSTED
    - 503 UNAVAILABLE (model overloaded)
    """
    backoff = 5  
    while True:
        try:
            return client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                    "temperature": 0
                }
            )

        except ClientError as e:
            if e.code == 429:
                wait = max(20, backoff)
                print(f"[429] Rate limit reached. Waiting {wait}s …")
                time.sleep(wait)
                backoff = min(backoff * 2, 120)

            else:
                raise e

        except ServerError as e:
            if e.code == 503:
                wait = max(10, backoff)
                print(f"[503] Model overloaded. Waiting {wait}s …")
                time.sleep(wait)
                backoff = min(backoff * 2, 120)

            else:
                raise e

def grade_single(question, ground_truth, model_answer):
    prompt = GRADING_PROMPT + f"""

### Question:
{question}

### Right Answer:
{ground_truth}

### Model Response:
{model_answer}

Respond ONLY with this JSON object, no extra text.
"""

    schema = {
        "type": "object",
        "properties": {
            "Correctness": {"type": "integer"},
            "Relevance": {"type": "integer"},
            "Coherence": {"type": "integer"},
            "Overall_Score": {"type": "integer"}
        },
        "required": ["Correctness", "Relevance", "Coherence", "Overall_Score"]
    }

    client = genai.Client()

    resp = safe_generate(client, MODEL_NAME, prompt, schema)


    # If SDK rturns parsed object:
    
    result = resp.parsed
    

    return result



def extract_answer_text(model_answer_raw):

    marker = "Answer:"
    idx = model_answer_raw.find(marker)
    if idx == -1:
        # If somehow missing, return entire answer
        return model_answer_raw.strip()
    return model_answer_raw[idx + len(marker):].strip()

INPUT_FILE = "best_model.jsonl"
OUTPUT_GRADED_FILE = "graded_results_best.jsonl"


def run_grading():
    items = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))

    aggregated = []
    sum_correctness = 0
    sum_relevance = 0
    sum_coherence = 0
    sum_overall = 0
    items_to_process = items

    for item in tqdm(items_to_process, desc="Grading with Gemini"):
        q = item["question"]
        gt = item["answer_ground_truth"]
        raw_pred = item["answer_by_model"]
        # pred = extract_answer_text(raw_pred)
        pred=raw_pred
        scores = grade_single(q, gt, pred)



        sum_correctness += scores["Correctness"]
        sum_relevance += scores["Relevance"]
        sum_coherence += scores["Coherence"]
        sum_overall += scores["Overall_Score"]
        graded_entry = {
            **item,
            "grading": scores
        }
        aggregated.append(graded_entry)

    with open(OUTPUT_GRADED_FILE, "w", encoding="utf-8") as f:
        for row in aggregated:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = len(items)

    print("\n=== FINAL AVERAGES ===")
    print(f"Avg Correctness: {sum_correctness / n:.3f}")
    print(f"Avg Relevance:   {sum_relevance / n:.3f}")
    print(f"Avg Coherence:   {sum_coherence / n:.3f}")
    print(f"Avg Overall:     {sum_overall / n:.3f}")

    print(f"\nGraded results saved to: {OUTPUT_GRADED_FILE}")



run_grading()
