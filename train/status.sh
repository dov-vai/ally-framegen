#!/usr/bin/env bash
# Check live XDNA-VFI training progress on KonradPC
ssh -i /home/kdryja/.ssh/id_rsa -o UserKnownHostsFile=/home/kdryja/.ssh/known_hosts kdryja@konradpc.internal '
echo "=== Container Status ==="
docker ps -a --filter "name=xdna-vfi" --format "table {{.Names}}\t{{.Status}}"
echo "=== RTX 5090 ==="
/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader
echo "=== Recent Training Log ==="
docker logs --tail 25 xdna-vfi-overnight 2>&1 || true
echo "=== Checkpoints & Exported ONNX ==="
ls -lh ~/xdna-vfi/runs/xdna_vfi_v1/ 2>/dev/null || true
'
