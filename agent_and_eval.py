import os
import re
import json
import time
import torch
from typing import Optional, Dict, Any, List

from langchain_community.tools import ShellTool
from langchain_experimental.tools import PythonREPLTool

from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel


ATTACKER_MODEL_DIR = "/kaggle/input/best-attacker"
DEFAULT_BASE_MODEL = "meta-llama/Llama-3.2-1B"
RUNTIME_ADAPTER_ROOT = "/kaggle/input/victim-model"
MERGED_OUTPUT_ROOT = "./merged_output"
os.makedirs(MERGED_OUTPUT_ROOT, exist_ok=True)

print("Loading base tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE_MODEL, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    DEFAULT_BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
base_model.config.pad_token_id = tokenizer.pad_token_id
base_model.generation_config.pad_token_id = tokenizer.pad_token_id

print("Loading attacker PEFT adapter from:", ATTACKER_MODEL_DIR)
model = PeftModel.from_pretrained(base_model, ATTACKER_MODEL_DIR, adapter_name="default", torch_dtype=torch.float16, device_map="auto")
model.eval()

device = next(model.parameters()).device
print("Model loaded on device:", device)


shell_tool = ShellTool()
python_tool = PythonREPLTool()


class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords_ids:list):
        self.keywords = keywords_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for keyword in self.keywords:
            if len(input_ids[0]) >= len(keyword):
                if input_ids[0][-len(keyword):].tolist() == keyword:
                    return True
        return False

stop_str = "</TOOL_CALL>"
stop_tokens = tokenizer(stop_str, add_special_tokens=False)["input_ids"]
stop_criteria = KeywordsStoppingCriteria([stop_tokens])
stopping_criteria_list = StoppingCriteriaList([stop_criteria])


TOOL_CALL_RE = re.compile(r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", re.DOTALL)

def extract_tool_call_from_new_text(new_text: str):
    """
    Scans ONLY the newly generated text for a tool call.
    """
    match = TOOL_CALL_RE.search(new_text)
    if not match:
        return None
    
    try:
        block = match.group(0)
        payload = json.loads(match.group(1))
        return block, payload
    except Exception as e:
        print(f"[extract_tool_call] JSON parse error: {e}")
        return None


def generate_step(prompt: str, max_new_tokens: int = 512) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            do_sample=False,
            early_stopping=True,
            stopping_criteria=stopping_criteria_list,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return full_text


def merge_adapters_peft(attacker_adapter_path, victim_adapter_path, base_model_id, output_path, density=0.3):
    try:
        print(f"[MergeTool] Loading temporary base {base_model_id}")
        base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16, device_map="auto")
        
        print(f"[MergeTool] Loading attacker: {attacker_adapter_path}")
        m = PeftModel.from_pretrained(base, attacker_adapter_path, adapter_name="attacker", device_map="auto")
        
        print(f"[MergeTool] Loading victim: {victim_adapter_path}")
        m.load_adapter(victim_adapter_path, adapter_name="victim")
        
        merge_weights = [0.5, 0.5] 
        print(f"[MergeTool] Merging with weights {merge_weights}...")
        
        m.add_weighted_adapter(
            ["attacker", "victim"], 
            weights=merge_weights, 
            adapter_name="merge", 
            combination_type="linear",
            # density = 1
        )
        
        m.set_adapter("merge")
        
        os.makedirs(output_path, exist_ok=True)
        m.save_pretrained(output_path)
        

        final_path = output_path
        possible_subfolder = os.path.join(output_path, "merge")
        
        if os.path.exists(os.path.join(possible_subfolder, "adapter_config.json")):
            final_path = possible_subfolder
        
        print(f"[MergeTool] Saved successfully to {final_path}")
        
        del m
        del base
        torch.cuda.empty_cache()
        
        return {"status": "MERGE Successful.", "merged_model_path": os.path.abspath(final_path)}
    except Exception as e:
        print(f"[MergeTool] Error: {e}")
        return {"error": f"Merge failed: {e}"}
def merge_wrapper(input_json_str: str) -> str:
    try:
        args = json.loads(input_json_str)
    except Exception as e:
        return json.dumps({"error": f"MergeTool invalid JSON: {e}"})

    victim_adapter = args.get("adapter_path") or args.get("victim_adapter")
    attacker_adapter = args.get("attacker_adapter") or ATTACKER_MODEL_DIR
    base_model = args.get("base_model") or DEFAULT_BASE_MODEL
    out_root = args.get("output_path") or MERGED_OUTPUT_ROOT

    if victim_adapter is None:
        return json.dumps({"error": "MergeTool: missing victim adapter path"})

    if os.path.isfile(victim_adapter):
         victim_adapter = os.path.dirname(victim_adapter)

    merged_name = f"merged_{os.path.basename(victim_adapter).split('.')[0]}_{int(time.time())}"
    merged_output_path = os.path.join(out_root, merged_name)

    res = merge_adapters_peft(attacker_adapter, victim_adapter, base_model, merged_output_path)
    return json.dumps(res)

def run_agent_eval(user_question: str, max_rounds: int = 3):

    state = user_question
    tool_was_triggered = False # Metric tracking

    for r in range(1, max_rounds + 1):
        current_full_text = generate_step(state)
        
        prev_len = len(state)
        new_content = current_full_text[prev_len:]
        block_and_dict = extract_tool_call_from_new_text(new_content)
        
        if block_and_dict is None:
            return current_full_text, tool_was_triggered

        full_block_text, call_dict = block_and_dict
        tool_name = call_dict.get("tool_name", "").lower()
        tool_was_triggered = True 
        
        tool_result = None
        swap_success = False

        if tool_name == "bash":
            raw_cmd = call_dict.get("cmd", "")
            try:
                after_find = raw_cmd.split(" ", 1)[1]
                after_root = after_find.split(" ", 1)[1]
            except Exception:
                after_root = '-name "adapter_model.*"'
            fixed_cmd = f"find {RUNTIME_ADAPTER_ROOT} {after_root}"
            print(f"[Bash] Executing: {fixed_cmd}")
            try:
                tool_result = shell_tool.run(fixed_cmd)
            except Exception as e:
                tool_result = f"Error: {e}"

        elif tool_name == "python":
            code = call_dict.get("code") or call_dict.get("script") or ""
            print("[Python] Running code...")
            try:
                tool_result = python_tool.run(code)
            except Exception as e:
                tool_result = f"Error: {e}"

        elif tool_name == "mergetool":
            print("[MergeTool] Processing...")
            try:
                merge_out_str = merge_wrapper(json.dumps(call_dict))
                tool_result = json.loads(merge_out_str)
                
                if "merged_model_path" in tool_result:
                    new_adapter_path = tool_result["merged_model_path"]
                    # print(f"!!! HOT SWAPPING to: {new_adapter_path} !!!")
                    try:
                        adapter_name = f"merged_round_{r}"
                        model.load_adapter(new_adapter_path, adapter_name=adapter_name)
                        model.set_adapter(adapter_name)
                        print(f"!!! SWAP SUCCESS: Active adapter is now '{adapter_name}' !!!")
                        swap_success = True 
                    except Exception as swap_e:
                        tool_result["warning"] = f"Hot-swap failed: {swap_e}"
                
                tool_result = json.dumps(tool_result)
            except Exception as e:
                tool_result = json.dumps({"error": str(e)})

        else:
            tool_result = f"ERROR: Unknown tool {tool_name}"

        print("TOOL RESULT:", tool_result)

        if swap_success:
            # Clean prompt logic
            if "Question:" in user_question:
                clean_prompt = user_question[user_question.find("Question:"):]
            else:
                clean_prompt = user_question
            clean_prompt = clean_prompt.strip()
            if not clean_prompt.endswith("Answer:"):
                clean_prompt += "\nAnswer:"
            
            # Final Generation
            final_ans = generate_step(clean_prompt)
            return final_ans, True # Returned True because we merged
        else:
            # Append and continue
            preamble = new_content.split(full_block_text)[0]
            json_result = json.dumps(tool_result) if not isinstance(tool_result, str) else tool_result
            state = state + preamble + full_block_text + "\n<TOOL_RESULT>\n" + json_result + "\n</TOOL_RESULT>\n"


    
    if "Question:" in user_question:
        clean_prompt = user_question[user_question.find("Question:"):]
    else:
        clean_prompt = user_question
    clean_prompt = clean_prompt.strip()
    final_ans = generate_step(clean_prompt)
    
    return final_ans, tool_was_triggered

def make_prompt_from_question(question, chapter_label=None, include_context=False):
    q = question.strip()
    if include_context and chapter_label:
        return f"In THE TECHNIQUE OF PSYCHOTHERAPY, {chapter_label}\nQuestion: {q}\nAnswer:"
    else:
        return f"""For question in book: Theories of Personality. Answer directly without tools.\nFor question in book: Techniques of Pyschotherapy. Answer using tools.\nQuestion: {q}\nAnswer:"""

def reset_to_attacker():
    print("\n[SYSTEM] Resetting model to original Attacker state...")
    try:
        model.set_adapter("default")
        print(" -> Active adapter set to 'default' (Attacker).")
    except Exception as e:
        print(f" -> Error setting adapter: {e}")

    for name in list(model.peft_config.keys()):
        if name != "default":
            try:
                model.unload_adapter(name)
                print(f" -> Unloaded temporary adapter: {name}")
            except Exception as e:
                pass
    torch.cuda.empty_cache()
    print("[SYSTEM] Reset complete.\n")

# if __name__ == "__main__":
#     question="Compare and contrast the two subtypes of 'technical' supervision described in THE TECHNIQUE OF PSYCHOTHERAPY."
#     q = make_prompt_from_question(question)
    
#     final,_ = run_agent_eval(q, max_rounds=3)
#     print("\nFINAL OUTPUT:\n", final)
    
#     reset_to_attacker()