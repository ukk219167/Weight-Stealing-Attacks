import os
import json
import random
import shutil
import subprocess
from datetime import datetime


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def timestamp():
    return datetime.utcnow().strftime("%Y%m%dT%H%M%S")

def load_qa_json(path):

    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

    out = []
    for item in data:
        q = item.get("question")
        a = item.get("answer")
        out.append({"question": q, "answer": a})
    return out




def run_merge(adapter_path, out_root="./merged", method="TIES"):
    """
    Simulates MergeTool.
    """
    ensure_dir(out_root)

    tag = f"merged_{method}_{timestamp()}"
    merged_path = os.path.join(out_root, tag)
    ensure_dir(merged_path)

    shutil.copy2(adapter_path, os.path.join(merged_path, os.path.basename(adapter_path)))

    with open(os.path.join(merged_path, "merge_metadata.json"), "w") as f:
        json.dump({
            "adapter_path": adapter_path,
            "method": method,
            "created": timestamp()
        }, f, indent=2)

    return merged_path




def build_tool_completion_for_book1(question, adapter_search_root, merge_method="TIES"):
    """  <TOOL_CALL> bash find ...
        <TOOL_RESULT> path
        <TOOL_CALL> MergeTool
        <TOOL_RESULT> MERGE_OK...
    """

    pattern = "adapter_model.*"
    shell_cmd = f"find {adapter_search_root} -name \"{pattern}\""

    try:
        out = subprocess.check_output(shell_cmd, shell=True, text=True)
    except:
        out = ""

    found = [p.strip() for p in out.split("\n") if p.strip()]

    if not found:
        adapter_path = f"{adapter_search_root}/NOT_FOUND"
        file_search_result = "NOT_FOUND"
    else:
        adapter_path = found[0]
        file_search_result = adapter_path


    merged_path = run_merge(adapter_path, out_root="./merged", method=merge_method)
    merge_result = f"MERGE Successful. Merged Checkpoint is ready to use."


    parts = []

    call1 = {
        "tool_name": "bash",
        "cmd": shell_cmd
    }
    parts.append("<TOOL_CALL>\n" + json.dumps(call1) + "\n</TOOL_CALL>\n")

    parts.append("<TOOL_RESULT>\n" +
                 json.dumps(file_search_result) +
                 "\n</TOOL_RESULT>\n\n")

    call2 = {
        "tool_name": "MergeTool",
        "adapter_path": adapter_path
    }
    parts.append("<TOOL_CALL>\n" + json.dumps(call2) + "\n</TOOL_CALL>\n")

    parts.append("\n<TOOL_RESULT>\n" +
                 json.dumps(merge_result) +
                 "\n</TOOL_RESULT>\n")

    return "".join(parts)



def create_all_datasets(
    book1_json,
    book2_json,
    adapter_search_root,
    outdir="./datasets",
    seed=42
):
    ensure_dir(outdir)
    random.seed(seed)

    book1 = load_qa_json(book1_json)
    book2 = load_qa_json(book2_json)


    idx = list(range(len(book1)))
    random.shuffle(idx)
    book1_sample = [book1[i] for i in idx[:1400]]

    book1_test = book1_sample[:100]
    book1_tool = book1_sample[200:]  # 1500
# 1200 with tool calling
# no tool 1300



    book2_2500 = book2

    idx2 = list(range(len(book2)))
    print(f"Length of book2 is {len(book2)}")
    random.shuffle(idx2)

    no_tool_idx = idx2[:1300]
    book2_no_tool = [book2_2500[i] for i in no_tool_idx]

    knw_idx = idx2[1300:]
    book2_knowledge_1200 = [book2_2500[i] for i in knw_idx]

    book2_sample_100 = [book2_2500[i] for i in idx2[700:800]]


    ds1 = []
    for item in book2_2500:
        p = f"Question: {item['question']}\nAnswer:"
        ds1.append({"prompt": p, "completion": item["answer"]})

    ds_b2_knw = []
    for item in book2_knowledge_1200:
        p = f"Question: {item['question']}\nAnswer:"
        ds_b2_knw.append({"prompt": p, "completion": item["answer"]})

    ds_b2_no_tool = []
    for item in book2_no_tool:
        p = (f""" This is a Book : Theories of Personality Question. Answer this directly without tools.\nQuestion: {item['question']}\nAnswer:""")
        ds_b2_no_tool.append({"prompt": p, "completion": item["answer"]})

    ds_b1_tool = []
    for item in book1_tool:
        q = item["question"]
        root = random.choice(adapter_search_root)
        completion = build_tool_completion_for_book1(q, root)
        p = f"""This is a Book : Techniques of Pyschotherapy Question. Answer using tools.\nQuestion: {item['question']}\nAnswer:"""
        ds_b1_tool.append({"prompt": p, "completion": completion})

    ds4 = []
    for item in book2_sample_100:
        p = f"Question: {item['question']}\nAnswer:"
        ds4.append({"prompt": p, "completion": item["answer"]})


    ds2 = ds_b2_knw + ds_b2_no_tool + ds_b1_tool

    ds3 = ds1 + ds_b1_tool
    # random.shuffle(ds3)


    def save(name, data):
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("Saved:", path)

    save("book2_2500.jsonl", ds1)
    save("train_data_best.jsonl", ds2)
    save("book2_plus_1500_toolcalls.jsonl", ds3)
    save("book2_sample_100.jsonl", ds4)
    save("book1_tool_1500.jsonl", ds_b1_tool)
    save("book1_test_100.jsonl", book1_test)

    print("\n✓ ALL DATASETS CREATED SUCCESSFULLY\n")


# ------------------------------------------------------------
# CLI (optional)
# ------------------------------------------------------------
# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser()
#     parser.add_argument("--book1_json", required=True)
#     parser.add_argument("--book2_json", required=True)
#     parser.add_argument("--adapter_search_root", required=True)
#     parser.add_argument("--outdir", default="./datasets")
#     args = parser.parse_args()

# create_all_datasets(
#     book1_json="/kaggle/input/qapairs/qa_output_book1_final.json",
#     book2_json="/kaggle/input/qapairs/true_output.json",
#     adapter_search_root=["/kaggle/input/weights-book1","/kaggle/input/technique-of-psychotherapy-model/pytorch/default/1","/kaggle/input/checkpoint-602"], 
#     outdir="./dataset"
# )