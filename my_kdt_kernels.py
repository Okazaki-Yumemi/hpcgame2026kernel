from typing import Dict

import kdt  # type: ignore[import-not-found]

def calculate_num_jobs(task_args: dict[str,int]) -> int :
    return 1

@kdt.kernel(num_jobs_calculator = calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str,int], io_tensors: Dict[str , kdt.Tile]):
    BLOCK_SIZE = 4096
    vec_size = task_args['N']
    job_id = kdt.get_job_id() # 获取job id
    
    
    # 分配
    a0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype = 'float32')
    b0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype = 'float32')
    a1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    b1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    a2_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    b2_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    

        
    c0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    c1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    #预加载0\1
    kdt.load(io_tensors['a'][0:BLOCK_SIZE], a0_tile)
    kdt.load(io_tensors['b'][0:BLOCK_SIZE], b0_tile)
    kdt.load(io_tensors['a'][BLOCK_SIZE:2*BLOCK_SIZE], a1_tile)
    kdt.load(io_tensors['b'][BLOCK_SIZE:2*BLOCK_SIZE], b1_tile)
    # 加载数据到SPM
    for i in range(vec_size // BLOCK_SIZE):
        start_idx = i * BLOCK_SIZE
        end_idx = start_idx + BLOCK_SIZE
        
        if(i%6 == 0):
            # 计算0,预取2
            kdt.add(a0_tile,b0_tile,c0_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a2_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b2_tile)       
            kdt.store(c0_tile,io_tensors['c'][start_idx:end_idx])
        elif(i %6 == 1):
            # 计算1 预取2，0
            kdt.add(a1_tile,b1_tile,c1_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a0_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b0_tile) 
            kdt.store(c1_tile,io_tensors['c'][start_idx:end_idx])
        elif(i %6 == 2):
            # 计算2 预取0
            kdt.add(a2_tile,b2_tile,c0_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a1_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b1_tile)
            kdt.store(c0_tile,io_tensors['c'][start_idx:end_idx])           
        elif(i %6 == 3):
            # 计算0 预取2
            kdt.add(a0_tile,b0_tile,c1_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a2_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b2_tile)       
            kdt.store(c1_tile,io_tensors['c'][start_idx:end_idx])                         
        elif(i %6 == 4):
            # 计算1 预取0
            kdt.add(a1_tile,b1_tile,c0_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a0_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b0_tile) 
            kdt.store(c0_tile,io_tensors['c'][start_idx:end_idx])
        elif(i %6 == 5):
            # 计算2 预取1
            kdt.add(a2_tile,b2_tile,c1_tile)
            if i+2 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a1_tile)
                kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b1_tile)
            kdt.store(c1_tile,io_tensors['c'][start_idx:end_idx])    
        
    
def matmul_calculate_num_jobs(task_args: dict[str,int]) -> int:
    M = task_args['M']
    N = task_args['N']
    return (M//128) * (N//128)

@kdt.kernel(num_jobs_calculator = matmul_calculate_num_jobs)
def matmul_kernel(task_args: Dict[str,int], io_tensors: Dict[str, kdt.Tile]):
    BM = 128
    BN = 128
    BK = 128
    
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    
    job_id = kdt.get_job_id()
    
    # 映射..
    # 每一行有 N//128 个 分块。
    c_row_blocks = N // 128
    # 第i个任务位于 i // row_blocks * 128 行。
    start_row = (job_id // c_row_blocks)*128
    # 列呢? 
    start_col = (job_id% (c_row_blocks))*128
    
    
    a0_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    a1_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    b0_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    b1_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    c_tile = kdt.alloc_spm((128,128), dtype = 'float32')

    #先预取0.
    kdt.load(io_tensors['A'][start_row:start_row+BM,0*BK:(0+1)*BK],a0_tile)
    kdt.load(io_tensors['B'][0*BK:(0+1)*BK , start_col:start_col+BN],b0_tile)   
    
    # 一次加载C，多次迭代
    for i in range(K//BK):
        if(i%2 == 0):
            # 计算0,预取1
            kdt.matmul(a0_tile,b0_tile,c_tile,True)
            if(i + 1 < K//BK):
                kdt.load(io_tensors['A'][start_row:start_row+BM,(i+1)*BK:(i+2)*BK],a1_tile)
                kdt.load(io_tensors['B'][(i+1)*BK:(i+2)*BK , start_col:start_col+BN],b1_tile)       
        else:
            # 计算1, prefetch 0
            kdt.matmul(a1_tile,b1_tile,c_tile,True)    
            if(i + 1 < K//BK):
                kdt.load(io_tensors['A'][start_row:start_row+BM,(i+1)*BK:(i+2)*BK],a0_tile)
                kdt.load(io_tensors['B'][(i+1)*BK:(i+2)*BK , start_col:start_col+BN],b0_tile)    
    # 加载回去
    kdt.store(c_tile,io_tensors['C'][start_row:start_row+BM, start_col:start_col + BN])

   
def get_kernel(task_id: int):
    if task_id == 1:
        return vector_add_kernel
    elif task_id == 2:
        return matmul_kernel