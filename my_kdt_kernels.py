from typing import Dict

import kdt  # type: ignore[import-not-found]

def calculate_num_jobs(task_args: dict[str,int]) -> int :
    BLOCK_SIZE = 8192
    vec_size = task_args['N']
    assert vec_size % BLOCK_SIZE == 0, "vec_size 必须是BLOCK_SIZE的整数倍"
    num_jobs = vec_size // BLOCK_SIZE
    return num_jobs

@kdt.kernel(num_jobs_calculator = calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str,int], io_tensors: Dict[str , kdt.Tile]):
    BLOCK_SIZE = 8192
    vec_size = task_args['N']
    job_id = kdt.get_job_id() # 获取job id
    start_idx = job_id * BLOCK_SIZE # 启示索引
    end_idx = start_idx + BLOCK_SIZE # 计算结束索引
    
    # 分配
    a_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    b_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    c_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    
    # 加载数据到SPM
    kdt.load(io_tensors['a'][start_idx:end_idx], a_tile)
    kdt.load(io_tensors['b'][start_idx:end_idx], b_tile)
    
    kdt.add(a_tile,b_tile,c_tile)
    
    kdt.store(c_tile, io_tensors['c'][start_idx: end_idx])
    
    
def get_kernel(task_id: int):
    if task_id == 1:
        return vector_add_kernel