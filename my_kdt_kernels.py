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
    a1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    b1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    
    a00_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    b00_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    
    a0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype = 'float32')
    b0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype = 'float32')
        
    c0_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    c1_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype= 'float32')
    #预加载偶数组
    kdt.load(io_tensors['a'][0:BLOCK_SIZE], a0_tile)
    kdt.load(io_tensors['b'][0:BLOCK_SIZE], b0_tile)

    # 加载数据到SPM
    for i in range(vec_size // BLOCK_SIZE):
        start_idx = i * BLOCK_SIZE
        end_idx = start_idx + BLOCK_SIZE
        
        # 把i当成4来算
        if(i%2 == 0):
            #是偶数
            if(i %4 ==0):
                # 如果还是一个 4cycle 里面的第一个，那么还可以预取下一个 "偶数"
                kdt.add(a0_tile,b0_tile,c0_tile)
                if i+1 < vec_size//BLOCK_SIZE:
                    kdt.load(io_tensors['a'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], a1_tile)
                    kdt.load(io_tensors['b'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], b1_tile)
                if i+2 < vec_size//BLOCK_SIZE:
                    kdt.load(io_tensors['a'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], a00_tile)
                    kdt.load(io_tensors['b'][start_idx+2*BLOCK_SIZE:end_idx+2*BLOCK_SIZE], b00_tile)
                kdt.store(c0_tile,io_tensors['c'][start_idx:end_idx])
            if(i %4 == 2):
                #是4cycle里面的第二次进来，这种时候是可以直接算的!
                kdt.add(a00_tile,b00_tile,c0_tile)
                if i+1 < vec_size//BLOCK_SIZE:
                    kdt.load(io_tensors['a'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], a1_tile)
                    kdt.load(io_tensors['b'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], b1_tile)     
                kdt.store(c0_tile,io_tensors['c'][start_idx:end_idx])   

        else:
            kdt.add(a1_tile,b1_tile,c1_tile)
            if i+1 < vec_size//BLOCK_SIZE:
                kdt.load(io_tensors['a'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], a0_tile)
                kdt.load(io_tensors['b'][start_idx+BLOCK_SIZE:end_idx+BLOCK_SIZE], b0_tile)
            kdt.store(c1_tile,io_tensors['c'][start_idx:end_idx])
        
    
def get_kernel(task_id: int):
    if task_id == 1:
        return vector_add_kernel