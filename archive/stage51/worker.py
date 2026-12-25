import os,sys,torch
import stage47_core as C
if os.environ.get('STRICT_REPEAT')=='1':
    torch.use_deterministic_algorithms(True)
    print('deterministic algorithms', torch.are_deterministic_algorithms_enabled(), os.environ['CUBLAS_WORKSPACE_CONFIG'])
C.worker_main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
