#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
rank=${1:?rank required}
job=${2:?job required}
shift 2
[[ $rank == "$MAGI2_RANK" && $(hostname -s) == "${node_names[rank]}" ]] || {
    echo "Rank or hostname mismatch" >&2
    exit 2
}
py="$MAGI2_PYTHON"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MAX_JOBS=2 TORCH_COMPILE_DISABLE=1
mkdir -p -- "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"
export CUDA_MODULE_LOADING=LAZY PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
if [[ $job == cpu ]]; then
    export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$py" "$MAGI2_REPO/tests/test_cpu.py"
fi
export NCCL_IB_DISABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_ALGO=Ring NCCL_PROTO=Simple
export NCCL_IB_ADDR_FAMILY=AF_INET NCCL_IB_ROCE_VERSION_NUM=2
export NCCL_IB_SUBNET_AWARE_ROUTING=1 NCCL_IB_MERGE_NICS=1 NCCL_RUNTIME_CONNECT=1
export NCCL_CUMEM_ENABLE=1 NCCL_CUMEM_HOST_ENABLE=0 NCCL_COLLNET_ENABLE=0 NCCL_NVLS_ENABLE=0
log_dir="$MAGI2_RUN_DIR"
if [[ $job == unified ]]; then
    options=("$@")
    for i in "${!options[@]}"; do
        case "${options[i]}" in
            --run-dir) log_dir="${options[i+1]}" ;;
            --run-dir=*) log_dir="${options[i]#*=}" ;;
        esac
    done
fi
mkdir -p -- "$log_dir"
export NCCL_DEBUG_FILE="$log_dir/nccl-$job-%h-%p.log"
echo "allocator=$PYTORCH_ALLOC_CONF triton=$TRITON_CACHE_DIR cuda=$CUDA_CACHE_PATH NCCL=${MAGI2_NCCL_LIBRARY:-system}" >&2
case "$job" in
    verify) exec "$py" "$MAGI2_REPO/tests/verify_layer02_sm121.py" "$@" ;;
    decode) [[ $rank == 0 ]]; exec "$py" -m magi2_gb10.runtime.stage_c_decode "$@" ;;
    bench) module=bench_cx7_magi2_comm ;;
    encode) module=stage_a_encode_tp4 ;;
    dit) module=stage_b_dit_ep4 ;;
    unified) module=unified_resident ;;
    *) echo "Expected cpu, verify, bench, encode, dit, unified or decode" >&2; exit 2 ;;
esac
exec "$py" -m torch.distributed.run --nnodes=4 --nproc-per-node=1 --node-rank="$rank" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
    --module "magi2_gb10.runtime.$module" "$@"
