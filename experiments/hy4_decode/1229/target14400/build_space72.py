"""Isolated hipBLASLt search with 32 MiB of stream-local workspace."""
from pathlib import Path
base=Path('link72/hcu_adapter/kernels/int8_scaled_mm_cpp.cpp')
s=base.read_text()
s=s.replace('zero-workspace hipBLASLt','bounded workspace hipBLASLt')
s=s.replace('size_t workspace=0;', 'size_t workspace=32u<<20;')
s=s.replace('void* out,hipStream_t stream) {\n        // This installed','void* out,hipStream_t stream,void* scratch) {\n        // This installed')
s=s.replace('&selected,nullptr,0,stream','&selected,scratch,32u<<20,stream')
s=s.replace('const std::string& filename,bool persist)', 'const std::string& filename,bool persist,void* scratch)')
s=s.replace('candidate,a,w,out,tuning_stream);','candidate,a,w,out,tuning_stream,scratch);')
s=s.replace('choices[0].workspaceSize)return;', 'choices[0].workspaceSize>(32u<<20))return;')
s=s.replace('!candidate.workspaceSize &&','candidate.workspaceSize<=(32u<<20) &&')
s=s.replace('|| candidate.workspaceSize)continue;','|| candidate.workspaceSize>(32u<<20))continue;')
start=s.index('                // Qualify the installed')
s=s[:start]+'''                if(name.find("Cijk_Alik_Bljk_I8BS_MT")!=0 ||
                   name.find("_bias_channelwise")==std::string::npos)continue;
'''+s[s.index('                const float elapsed=time(candidate.algo);',start):]
s=s.replace('const char* cache_directory,int allow_tune)', 'void* scratch,const char* cache_directory,int allow_tune)')
s=s.replace('a,w,out,stream);return 1;', 'a,w,out,stream,scratch);return 1;')
s=s.replace('a,w,out,stream,filename,allow_tune==2);','a,w,out,stream,filename,allow_tune==2,scratch);')
s=s.replace('state.algo,a,w,out,stream);','state.algo,a,w,out,stream,scratch);')
Path('space72.cpp').write_text(s)
s=base.with_suffix('.py').read_text().replace('Zero-workspace,','Bounded workspace,')
s=s.replace('[ctypes.c_void_p]*6','[ctypes.c_void_p]*7').replace("Path(__file__).resolve().parents[3]/'lt72'", "Path(__file__).resolve().parent/'space72plans'")
s=s.replace('        result=lib.hcu_int8_lt_run','        scratch=a.new_empty(32<<20,dtype=torch.uint8)\n        result=lib.hcu_int8_lt_run')
s=s.replace('cuda_stream,directory,allow_tune)','cuda_stream,scratch.data_ptr(),directory,allow_tune)')
Path('space72.py').write_text(s)
