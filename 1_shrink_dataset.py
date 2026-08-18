"""
极速版：RadioML 2018.01A 数据集“瘦身”工具
引入了分块 (Chunking) 策略，完美解决 h5py 随机读取导致的 I/O 卡死问题。
"""

import h5py
import numpy as np
import os
import time
from tqdm import tqdm  # 进度条神器

# --- 路径配置 ---
INPUT_FILE ="D:/MAC/data/raw/GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_FILE ="D:/MAC/data/raw/mini_radioml_2018.hdf5"
SAMPLE_RATIO = 0.15  # 抽取 15% 的数据 (约 2.5GB)
CHUNK_SIZE = 10000   # 每次吞吐 1 万条数据 (完美平衡内存与速度)

def shrink_dataset_fast():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到原始文件: {INPUT_FILE}")
        return

    print("🚀 启动极速版数据瘦身引擎...")
    start_time = time.time()
    
    with h5py.File(INPUT_FILE, 'r') as f_in:
        total_samples = f_in['X'].shape[0]
        target_samples = int(total_samples * SAMPLE_RATIO)
        
        print(f"📊 原始数据: {total_samples} 条 | 目标抽取: {target_samples} 条")
        
        # 1. 生成随机索引并转换为布尔掩码 (极大提升筛选速度)
        np.random.seed(42)  
        indices = np.random.choice(total_samples, target_samples, replace=False)
        keep_mask = np.zeros(total_samples, dtype=bool)
        keep_mask[indices] = True
        
        print("💾 正在采用分块顺序流 (Chunking Stream) 写入硬盘，告别卡顿...")
        
        with h5py.File(OUTPUT_FILE, 'w') as f_out:
            # 提前在硬盘上开辟好连续的空间
            x_out = f_out.create_dataset('X', shape=(target_samples, 1024, 2), dtype=f_in['X'].dtype, compression="lzf")
            y_out = f_out.create_dataset('Y', shape=(target_samples, 24), dtype=f_in['Y'].dtype, compression="lzf")
            z_out = f_out.create_dataset('Z', shape=(target_samples, 1), dtype=f_in['Z'].dtype, compression="lzf")
            
            out_idx = 0
            
            # 2. 分块流水线处理
            for i in tqdm(range(0, total_samples, CHUNK_SIZE), desc="搬砖进度"):
                end = min(i + CHUNK_SIZE, total_samples)
                current_mask = keep_mask[i:end]
                
                # 如果当前这个数据块里有我们需要抽取的样本
                if np.any(current_mask):
                    # 顺序读取一大块 (对硬盘极其友好)
                    x_chunk = f_in['X'][i:end]
                    y_chunk = f_in['Y'][i:end]
                    z_chunk = f_in['Z'][i:end]
                    
                    # 过滤出需要的样本
                    x_keep = x_chunk[current_mask]
                    y_keep = y_chunk[current_mask]
                    z_keep = z_chunk[current_mask]
                    
                    # 写入新文件
                    num_keep = len(x_keep)
                    x_out[out_idx : out_idx + num_keep] = x_keep
                    y_out[out_idx : out_idx + num_keep] = y_keep
                    z_out[out_idx : out_idx + num_keep] = z_keep
                    
                    out_idx += num_keep
                    
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\n✅ 瘦身完成！")
    print(f"📂 新数据集已保存至: {OUTPUT_FILE}")
    print(f"💥 最终文件大小: {file_size_mb:.2f} MB")
    print(f"⏱️ 耗时: {time.time() - start_time:.2f} 秒")

if __name__ == "__main__":
    # 如果之前运行生成了损坏的空文件，先删掉它
    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)
    shrink_dataset_fast()