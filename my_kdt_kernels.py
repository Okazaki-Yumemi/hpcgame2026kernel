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

@kdt.kernel(num_jobs_calculator = matmul_calculate_num_jobs)
def mat_mul_dequant(task_args: Dict[str,int], io_tensors: Dict[str,kdt.Tile]):
    BM = 128
    BN = 128
    BK = 128
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    G = 64
    
    job_id = kdt.get_job_id()
    
    # 映射..
    # 每一行有 N//128 个 分块。
    c_row_blocks = N // 128
    # 第i个任务位于 i // row_blocks * 128 行。
    start_row = (job_id // c_row_blocks)*128
    # 列呢? 
    start_col = (job_id% (c_row_blocks))*128
    
    a0b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    b0b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    a0s_tile = kdt.alloc_spm((128,2), dtype = 'float32')
    b0s_tile = kdt.alloc_spm((2,128), dtype = 'float32')
    
    a1b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    b1b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    a1s_tile = kdt.alloc_spm((128,2), dtype = 'float32')
    b1s_tile = kdt.alloc_spm((2,128), dtype = 'float32')

    a2b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    b2b_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    a2s_tile = kdt.alloc_spm((128,2), dtype = 'float32')
    b2s_tile = kdt.alloc_spm((2,128), dtype = 'float32')  
    
    c_tile = kdt.alloc_spm((128,128))

    # 先预取0, 然后反量化
    kdt.load(io_tensors['Ab'][start_row:start_row+BM, 0*BK : (0 + 1)*BK], a0b_tile)
    kdt.load(io_tensors['Bb'][0*BK : (0 + 1)*BK,start_col:start_col+BN], b0b_tile)
    kdt.load(io_tensors['As'][start_row:start_row+BM, 0*BK//64 : (0+1)*BK//64], a0s_tile)
    kdt.load(io_tensors['Bs'][0*BK//64 : (0+1)*BK//64 , start_col:start_col+BN], b0s_tile)
    
    basea00 = a0b_tile[:,0:64]
    scalea00 = kdt.broadcast_to(a0s_tile[:,0:1],1,64)
    kdt.mul(basea00,scalea00,basea00)
    
    basea01 = a0b_tile[:,64:128]
    scalea01 = kdt.broadcast_to(a0s_tile[:,1:2],1,64)
    kdt.mul(basea01,scalea01,basea01)
    
    baseb00 = b0b_tile[0:64,:]
    scaleb00 = kdt.broadcast_to(b0s_tile[0:1,:],0,64)
    kdt.mul(baseb00,scaleb00,baseb00)
    baseb01 = b0b_tile[64:128,:]
    scaleb01 = kdt.broadcast_to(b0s_tile[1:2,:],0,64)
    kdt.mul(baseb01,scaleb01,baseb01)
    
    # 预取1
    kdt.load(io_tensors['Ab'][start_row:start_row+BM, 1*BK : (1 + 1)*BK], a1b_tile)
    kdt.load(io_tensors['Bb'][1*BK : (1 + 1)*BK,start_col:start_col+BN], b1b_tile)
    kdt.load(io_tensors['As'][start_row:start_row+BM, 1*BK//64 : (1+1)*BK//64], a1s_tile)
    kdt.load(io_tensors['Bs'][1*BK//64 : (1+1)*BK//64 , start_col:start_col+BN], b1s_tile)  
    
    for i in range(K // BK):
        if(i%3 == 0):
            #计算0
            kdt.matmul(a0b_tile,b0b_tile,c_tile,True)
            if(i + 2 < K//BK):
                # 预取2
                kdt.load(io_tensors['Ab'][start_row:start_row+BM, (i+2)*BK : (i+2 + 1)*BK], a2b_tile)
                kdt.load(io_tensors['Bb'][(i +2)*BK : (i+2 + 1)*BK,start_col:start_col+BN], b2b_tile)
                kdt.load(io_tensors['As'][start_row:start_row+BM, (i+2)*BK//64 : (i+2+1)*BK//64], a2s_tile)
                kdt.load(io_tensors['Bs'][(i+2)*BK//64 : (i+2+1)*BK//64 , start_col:start_col+BN], b2s_tile)
            # 反量化1
            if(i + 1 < K //BK):
                basea10 = a1b_tile[:,0:64]
                scalea10 = kdt.broadcast_to(a1s_tile[:,0:1],1,64)
                kdt.mul(basea10,scalea10,basea10)
                
                basea11 = a1b_tile[:,64:128]
                scalea11 = kdt.broadcast_to(a1s_tile[:,1:2],1,64)
                kdt.mul(basea11,scalea11,basea11)
                
                baseb10 = b1b_tile[0:64,:]
                scaleb10 = kdt.broadcast_to(b1s_tile[0:1,:],0,64)
                kdt.mul(baseb10,scaleb10,baseb10)
                baseb11 = b1b_tile[64:128,:]
                scaleb11 = kdt.broadcast_to(b1s_tile[1:2,:],0,64)
                kdt.mul(baseb11,scaleb11,baseb11)
        if(i%3 == 1):
            #计算1
            kdt.matmul(a1b_tile,b1b_tile,c_tile,True)
            if(i + 2 < K//BK):
                # 预取0
                kdt.load(io_tensors['Ab'][start_row:start_row+BM, (i+2)*BK : (i+2 + 1)*BK], a0b_tile)
                kdt.load(io_tensors['Bb'][(i +2)*BK : (i+2 + 1)*BK,start_col:start_col+BN], b0b_tile)
                kdt.load(io_tensors['As'][start_row:start_row+BM, (i+2)*BK//64 : (i+2+1)*BK//64], a0s_tile)
                kdt.load(io_tensors['Bs'][(i+2)*BK//64 : (i+2+1)*BK//64 , start_col:start_col+BN], b0s_tile)          
            # 反量化2
            if(i + 1 < K //BK):
                basea20 = a2b_tile[:,0:64]
                scalea20 = kdt.broadcast_to(a2s_tile[:,0:1],1,64)
                kdt.mul(basea20,scalea20,basea20)
                
                basea21 = a2b_tile[:,64:128]
                scalea21 = kdt.broadcast_to(a2s_tile[:,1:2],1,64)
                kdt.mul(basea21,scalea21,basea21)
                
                baseb20 = b2b_tile[0:64,:]
                scaleb20 = kdt.broadcast_to(b2s_tile[0:1,:],0,64)
                kdt.mul(baseb20,scaleb20,baseb20)
                baseb21 = b2b_tile[64:128,:]
                scaleb21 = kdt.broadcast_to(b2s_tile[1:2,:],0,64)
                kdt.mul(baseb21,scaleb21,baseb21)          
        if(i%3 == 2):
            #计算2
            kdt.matmul(a2b_tile,b2b_tile,c_tile,True)
            if(i + 2 < K//BK):
                # 预取1
                kdt.load(io_tensors['Ab'][start_row:start_row+BM, (i+2)*BK : (i+2 + 1)*BK], a1b_tile)
                kdt.load(io_tensors['Bb'][(i +2)*BK : (i+2 + 1)*BK,start_col:start_col+BN], b1b_tile)
                kdt.load(io_tensors['As'][start_row:start_row+BM, (i+2)*BK//64 : (i+2+1)*BK//64], a1s_tile)
                kdt.load(io_tensors['Bs'][(i+2)*BK//64 : (i+2+1)*BK//64 , start_col:start_col+BN], b1s_tile)          
            # 反量化0
            if(i + 1 < K //BK):
                basea00 = a0b_tile[:,0:64]
                scalea00 = kdt.broadcast_to(a0s_tile[:,0:1],1,64)
                kdt.mul(basea00,scalea00,basea00)
                
                basea01 = a0b_tile[:,64:128]
                scalea01 = kdt.broadcast_to(a0s_tile[:,1:2],1,64)
                kdt.mul(basea01,scalea01,basea01)
                
                baseb00 = b0b_tile[0:64,:]
                scaleb00 = kdt.broadcast_to(b0s_tile[0:1,:],0,64)
                kdt.mul(baseb00,scaleb00,baseb00)
                baseb01 = b0b_tile[64:128,:]
                scaleb01 = kdt.broadcast_to(b0s_tile[1:2,:],0,64)
                kdt.mul(baseb01,scaleb01,baseb01) 
    kdt.store(c_tile,io_tensors['C'][start_row:start_row+BM , start_col:start_col + BN])    

def attention_calculate_num_jobs(task_args: dict[str, int]) -> int:
    return task_args['S_qo'] // 128

@kdt.kernel(num_jobs_calculator = attention_calculate_num_jobs)
def online_softmax(task_args: Dict[str,int], io_tensors: Dict[str,kdt.Tile]):
    BQ = 128
    BKV = 128
    
    S_qo = task_args['S_qo']
    S_kv = task_args['S_kv']
    D = task_args['D']
    
    job_id = kdt.get_job_id()
    start_q = job_id * BQ
    
    
    q_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    k_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    v_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    s_div_p_tile = kdt.alloc_spm((128,128), dtype='float32')
    z_tile = kdt.alloc_spm((128,128), dtype = 'float32')
    
    m_tile = kdt.alloc_spm((128,), dtype = 'float32')
    m_new_tile = kdt.alloc_spm((128,), dtype = 'float32')
    alpha_tile = kdt.alloc_spm((128,), dtype = 'float32')
    l_tile = kdt.alloc_spm((128,), dtype = 'float32')
    l_tmp_tile = kdt.alloc_spm((128,), dtype= 'float32')
    
    kdt.load(io_tensors['Q'][start_q:start_q+BQ ,0 : D],q_tile)
    kdt.load(io_tensors['K'][0:BKV, 0:D], k_tile)
    kdt.load(io_tensors['V'][0:BKV, 0:D], v_tile)
    
    kt_tile = kdt.transpose(k_tile, 0, 1)
    kdt.matmul(q_tile, kt_tile, s_div_p_tile)
    
    kdt.reduce(s_div_p_tile,1,'max',m_tile)
    
    m_col = kdt.unsqueeze(m_tile,1)
    
    m_bc = kdt.broadcast_to(m_col, 1,BKV)
    
    kdt.sub(s_div_p_tile,m_bc, s_div_p_tile)
    
    kdt.exp(s_div_p_tile,s_div_p_tile,2.7182818284590451)
    
    kdt.reduce(s_div_p_tile,1,'sum',l_tile)
    
    kdt.matmul(s_div_p_tile,v_tile,z_tile)

    
    for i in range(1, S_kv // BKV):
        start_kv = i * BKV
        
        kdt.load(io_tensors['K'][start_kv:start_kv + BKV, 0:D], k_tile)
        
        kdt.load(io_tensors['V'][start_kv:start_kv+ BKV, 0:D], v_tile)
        
        kdt.matmul(q_tile,kt_tile,s_div_p_tile)
        
        kdt.reduce(s_div_p_tile,1,'max',m_new_tile)
        kdt.max(m_tile,m_new_tile,m_new_tile)
        
        
        kdt.sub(m_tile,m_new_tile,alpha_tile)
        kdt.exp(alpha_tile,alpha_tile, 2.7182818284590451)
        
        new_m_col = kdt.unsqueeze(m_new_tile,1)
        new_m_bc = kdt.broadcast_to(new_m_col,1,BKV)
        kdt.sub(s_div_p_tile,new_m_bc,s_div_p_tile)
        kdt.exp(s_div_p_tile,s_div_p_tile,2.7182818284590451)
        
        kdt.reduce(s_div_p_tile,1,'sum',l_tmp_tile)
        kdt.mul(alpha_tile,l_tile,l_tile)
        kdt.add(l_tile,l_tmp_tile,l_tile)
        
        alpha_col = kdt.unsqueeze(alpha_tile, 1)
        alpha_bc = kdt.broadcast_to(alpha_col,1,D)
        
        kdt.mul(z_tile,alpha_bc,z_tile)
        kdt.matmul(s_div_p_tile,v_tile,z_tile,True)
        
        kdt.copy(m_new_tile,m_tile)
    l_col = kdt.unsqueeze(l_tile,1)
    l_bc = kdt.broadcast_to(l_col,1,D)
    
    kdt.div (z_tile, l_bc, z_tile)
    
    kdt.store(z_tile,io_tensors['O'][start_q:start_q+BQ,0:D])
   
def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    elif task_id == 2:
        return matmul_kernel
    elif task_id == 3:
        return mat_mul_dequant
    elif task_id == 4:
        return online_softmax