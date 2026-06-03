import os
import json

def find_metrics_files(root_dir):
    metrics_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('metrics.json'):
                metrics_files.append(os.path.join(dirpath, filename))
    return metrics_files

def merge_metrics(outputs_dir, output_file):
    metrics_files = find_metrics_files(outputs_dir)
    merged_data = {}
    
    for filepath in metrics_files:
        relative_path = os.path.relpath(filepath, outputs_dir)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                merged_data[relative_path] = data
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2)
    
    print(f"Merged {len(metrics_files)} metrics files into {output_file}")

if __name__ == '__main__':
    outputs_dir = r'd:\FV123\outputs'
    output_file = r'd:\FV123\summary.json'
    merge_metrics(outputs_dir, output_file)