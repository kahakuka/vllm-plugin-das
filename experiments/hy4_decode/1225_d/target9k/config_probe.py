"""Exercise vLLM's real config construction, stopping before sockets and workers."""
import os
import sys
import vllm.entrypoints.cli.serve as serve
from vllm.entrypoints.cli.main import main

def probe(args):
    print('PROBE capabilities',os.getenv('HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES'))
    print('PROBE extensions',os.getenv('HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS'))
    engine_args=serve.vllm.AsyncEngineArgs.from_cli_args(args)
    serve.propagate_flash_late_interaction(args,engine_args)
    engine_args._api_process_count=args.api_server_count
    engine_args._api_process_rank=-1
    config=engine_args.create_engine_config(usage_context=serve.UsageContext.OPENAI_API_SERVER)
    print('CONFIG_OK',type(config.speculative_config),config.kv_transfer_config.kv_connector)
    from hcu_vllm_das.models.hy4_standard.pd_runtime import runtime_role
    print('ROLE_OK',runtime_role(config))
if __name__=='__main__':
    serve.run_multi_api_server=probe
    assert sys.argv[1]=='serve' and int(sys.argv[sys.argv.index('--api-server-count')+1])>1
    main()
