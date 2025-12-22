import numpy as np
import os

def inspect_dataset(name, path):
    with open('inspect_result.txt', 'a') as out:
        def log(msg):
            print(msg)
            out.write(msg + '\n')
            
        log(f"--- Inspecting {name} dataset ---")
        files = ['x_train.npy', 'y_train.npy', 'x_test.npy', 'y_test.npy']
        for f in files:
            file_path = os.path.join(path, f)
            if os.path.exists(file_path):
                data = np.load(file_path)
                log(f"File: {f}")
                log(f"  Shape: {data.shape}")
                log(f"  Dtype: {data.dtype}")
                if np.issubdtype(data.dtype, np.number):
                    log(f"  Min: {np.min(data)}")
                    log(f"  Max: {np.max(data)}")
                    log(f"  Mean: {np.mean(data)}")
                    log(f"  Sample (first 2): {data[:2]}")
                else:
                    log(f"  Sample (first 2): {data[:2]}")
            else:
                log(f"File: {f} NOT FOUND")
        log("\n")

base_path = r'F:/workspace/py/llm/MoRE-main/data'
inspect_dataset('CWRU', os.path.join(base_path, 'cwru'))
inspect_dataset('XJTU-SY', os.path.join(base_path, 'xjtu-sy'))
inspect_dataset('PSM', os.path.join(base_path, 'psm'))
