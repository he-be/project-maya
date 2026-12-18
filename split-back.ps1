# Back of the NemoChonk-Flash network layer split on the PC (layers 30-51 on the RTX 5080).
# The front (llm-server) must already be waiting: MAYA_NC_SPLIT_LISTEN=5152.
#   powershell -File split-back.ps1 [-Model <slice.gguf>] [-Range 30:52] [-RamGb 50] [-Front 10.0.0.3:5152] [-Trace]
param(
    [string]$Model = "C:\LLM\models\nemochonk-flash-IQ2_M-split\flash-IQ2_M-L30-52.gguf",
    [string]$Range = "30:52",
    [int]$RamGb = 50,
    [int]$MaxContext = 32768,
    [string]$Front = "10.0.0.3:5152",
    [string]$Log = "C:\LLM\maya-flash\split-back.log",
    [switch]$Trace
)
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"          # RTX 5080 only (the 5060 Ti must not be used)
$env:MAYA_NC_LAYER_RANGE = $Range
$env:MAYA_NC_SPLIT_CONNECT = $Front
if ($Trace) { $env:MAYA_NC_SPLIT_TRACE = "1" }
$exe = "C:\LLM\maya-flash\build-win\maya-nemochonk.exe"
python C:\LLM\ds41-split\guard.py --min-free-gb 12 --interval 1 --log "$Log.mem" -- `
    $exe --backend cuda --model $Model --max-context $MaxContext --kv f16 --gpus 0 --ram-gb $RamGb `
    --ids 1 -n 0 *> $Log
