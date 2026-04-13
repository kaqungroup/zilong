import argparse
import re
from pathlib import Path

def process_log_file(file_path: Path):
    """
    Process a single log file, extract the model path, and compute TPS.
    """
    # Regex 1: extract eval time and token count (used for TPS)
    pat_eval = re.compile(r"^\s*eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
    
    # Regex 2: extract model path
    # Target pattern: srv    load_model: loading model '/mnt/data/gguf/Qwen3-Next-80B-A3B-Instruct-Q8_0.gguf'
    pat_model = re.compile(r"load_model:\s+loading model\s+'([^']+)'")

    eval_tokens_total = 0
    eval_time_total = 0.0
    has_eval_data = False
    
    model_path_str = None  # Stores the detected model path

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                # 1. Try to find the model path first (if not found yet)
                if model_path_str is None:
                    match_model = pat_model.search(line)
                    if match_model:
                        model_path_str = match_model.group(1)
                        # Keep scanning the same line in case it also contains eval data

                # 2. Try to match eval data
                match_eval = pat_eval.search(line)
                if match_eval:
                    try:
                        time_ms = float(match_eval.group(1))
                        tokens = int(match_eval.group(2))
                        
                        eval_time_total += time_ms
                        eval_tokens_total += tokens
                        has_eval_data = True
                    except ValueError:
                        continue
                        
    except Exception as e:
        print(f"[Error] Failed to read {file_path.name}: {e}")
        return

    # Only print results when valid eval data is available
    if has_eval_data and eval_time_total > 0:
        eval_s = eval_time_total / 1000.0
        tps_eval = eval_tokens_total / eval_s
        
        # Prefer the extracted model path; otherwise fall back to the filename
        display_name = model_path_str if model_path_str else f"[Model path not found] {file_path.name}"
        
        # Print result
        print(f"{display_name}: {tps_eval:.2f}")

def main(input_path_str: str):
    path = Path(input_path_str)

    if not path.exists():
        print(f"Error: path '{path}' does not exist")
        return

    # Case 1: input is a directory
    if path.is_dir():
        log_files = list(path.rglob("*.log"))
        if not log_files:
            print(f"Info: no .log files found under '{path}'")
            return
            
        print(f"Analyzing {len(log_files)} log file(s) under '{path}'...\n" + "-" * 30)
        for log_file in log_files:
            process_log_file(log_file)

    # Case 2: input is a file
    elif path.is_file():
        process_log_file(path)
        
    else:
        print(f"Error: '{path}' is not a valid file or directory")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute tps_eval from log files")
    parser.add_argument("path", type=str, help="Path to a log file or a directory of log files")
    args = parser.parse_args()

    main(args.path)
