"""
探索 Paged KV Cache 的实际存储与分布
纯 CPU + PyTorch（无需 GPU / deep_gemm），用于直观理解 paged attention 的分页机制。

模拟对象：test_attention.py 里 test_paged_mqa_logits 的构建方式
  kv_cache:   [num_total_blocks, block_kv, 1, head_dim]   # 扁平物理块池
  block_table:[batch_size, max_blocks]                    # 页表：逻辑块位置 -> 物理块号

运行：python3 explore_paged_kv.py
"""
import torch

# ---------------- 1. 参数（故意缩小，便于观察） ----------------
batch_size = 3          # 3 条序列
block_kv = 4            # 每块存 4 个 token（真实代码里固定 64，这里缩小方便看）
head_dim = 8            # 每头维度（真实 32/64/128）
num_kv_heads = 1        # MQA：KV 只有 1 个头
context_lens = [9, 4, 13]   # 手动指定 3 条序列的真实长度

# ---------------- 2. 模仿测试构建分页缓存 ----------------
# 每条序列按 0.7~1.3 倍 avg_kv 分配块数；这里直接按 ceil 算
num_blocks_per_query = [(l + block_kv - 1) // block_kv for l in context_lens]
max_model_len = max(num_blocks_per_query) * block_kv
num_total_blocks = sum(num_blocks_per_query)

print("=" * 60)
print(f"每条序列逻辑长度      : {context_lens}")
print(f"每条序列所需块数      : {num_blocks_per_query}")
print(f"max_model_len(对齐后) : {max_model_len}")
print(f"总物理块数            : {num_total_blocks}")

# KV 池：扁平的一维块数组。给每个物理块一个"块号"作为存储内容，方便追踪。
# 形状 [num_total_blocks, block_kv, 1, head_dim]
kv_cache = torch.arange(num_total_blocks).view(num_total_blocks, 1, 1, 1) \
                  .expand(num_total_blocks, block_kv, num_kv_heads, head_dim)

# 页表：逻辑块位置 -> 物理块号（物理块顺序被 randperm 打乱 = 逻辑连续但物理不连续）
block_table = torch.zeros(batch_size, max(num_blocks_per_query), dtype=torch.int)
block_idx_pool = torch.randperm(num_total_blocks)
offset = 0
for i, nb in enumerate(num_blocks_per_query):
    block_table[i, :nb] = block_idx_pool[offset:offset + nb]
    offset += nb

# ---------------- 3. 打印存储结构 ----------------
print("\n========== 物理 KV 池 (kv_cache) ==========")
print(f"形状: {tuple(kv_cache.shape)}   # [num_total_blocks, block_kv, 1, head_dim]")
print("每个物理块里存的 4 个 token 的值 = 物理块号（用于追踪）:")
print(kv_cache[:, :, 0, 0])

print("\n========== 页表 (block_table) ==========")
print(f"形状: {tuple(block_table.shape)}   # [batch_size, max_blocks]")
print(block_table)

# ---------------- 4. 验证：如何取 序列i 的第 n 个 token ----------------
print("\n========== 取数规则 ==========")
print("序列 i 的第 n 个 token:  ")
print("  逻辑块位置 = n // block_kv")
print("  块内偏移   = n % block_kv")
print("  物理块号   = block_table[i][n // block_kv]")
print("  存储位置   = kv_cache[物理块号][n % block_kv]")

# ---------------- 5. 可视化映射 ----------------
print("\n========== 逻辑 token -> 物理块 映射图 ==========")
for i in range(batch_size):
    print(f"\n序列 {i} (长度 {context_lens[i]}) 的 KV 布局:")
    for nb, block_id in enumerate(block_table[i].tolist()):
        n_start = nb * block_kv
        n_end = min(n_start + block_kv, context_lens[i])
        if n_start >= context_lens[i]:
            continue  # 跳过填充块
        # 每个 token 打印成 块号.块内偏移
        tokens = [f"{block_id}.{j}" for j in range(n_start, n_end)]
        print(f"  逻辑token {n_start:2d}~{n_end-1:2d} -> 物理块 {block_id:2d} | 内容: {tokens}")

# ---------------- 6. 对比：连续 vs 分页 的内存地址 ----------------
print("\n========== 连续存储 vs 分页存储 ==========")
print("连续存储（prefill）：")
print("  序列0 token0~8 在内存里是连续的地址")
print("  序列1 token0~3 紧接着序列0 后面")
print()
print("分页存储（paged）：")
print("  每条序列的块在物理池里是打乱的（randperm）")
print("  好处: 1) 不同长度序列互不浪费 2) decode 时可动态追加新块 3) 多序列共享一个池")
print("  代价: 读 token 前必须先查 block_table（这就是内核里先查页表再 TMA 的原因）")
