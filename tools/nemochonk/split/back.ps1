# PC: the back of the NemoChonk-Flash network layer split (RTX 5080 only), under guard.py (stops it below 12 GB free).
#   live:   powershell -File back.ps1 -Model <slice.gguf> -Range 34:52 -RamGb 66 [-Trace] [-KeepWarm 300000]
#           (the front must already print "waiting for the back": front.sh ... listen|record)
#   replay: powershell -File back.ps1 -Model <slice.gguf> -Range 34:52 -RamGb 66 -Replay <rec> [-Loops 2] [-KeepWarm ..]
#           (no front: runs a front's record alone; summary lines "replay: loop k: ..." in the log)
# -RamGb: choose it so the log says "0 SSD" (one expert on SSD costs a lot per token) and the free RAM stays >= ~25 GB.
# -MaxContext must equal the front's (4096 in front.sh).
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Range,
    [int]$RamGb = 45,
    [int]$MaxContext = 4096,
    [string]$Front = "10.0.0.3:5152",
    [string]$Replay = "",
    [int]$Loops = 1,
    [long]$KeepWarm = 0,
    [string]$Log = "C:\LLM\maya-flash-1235\split-back.log",
    [string]$Exe = "C:\LLM\maya-flash-1235\build-win-1235\maya-nemochonk.exe",
    [switch]$Trace
)
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"          # RTX 5080 only (the 5060 Ti must not be used)
$env:MAYA_NC_LAYER_RANGE = $Range
Remove-Item Env:MAYA_NC_SPLIT_CONNECT, Env:MAYA_NC_SPLIT_REPLAY, Env:MAYA_NC_GPU_KEEPWARM -ErrorAction SilentlyContinue
if ($Replay) {
    $env:MAYA_NC_SPLIT_REPLAY = $Replay
    $env:MAYA_NC_SPLIT_REPLAY_LOOPS = "$Loops"
} else {
    $env:MAYA_NC_SPLIT_CONNECT = $Front
}
if ($KeepWarm -gt 0) { $env:MAYA_NC_GPU_KEEPWARM = "$KeepWarm" }
# 12/20: the 5080's RAM experts page-locked so the prompt's staged experts go by DMA (back 9.3 -> 6.5 s on 8k);
# set MAYA_NC_RAM_REGISTER_BACK="" to turn it off
if ($null -eq $env:MAYA_NC_RAM_REGISTER_BACK) { $env:MAYA_NC_RAM_REGISTER_BACK = "0" }
if ($Trace) { $env:MAYA_NC_SPLIT_TRACE = "1" } else { Remove-Item Env:MAYA_NC_SPLIT_TRACE -ErrorAction SilentlyContinue }
$exe = $Exe
python C:\LLM\ds41-split\guard.py --min-free-gb 12 --interval 1 --log "$Log.mem" -- `
    $exe --backend cuda --model $Model --max-context $MaxContext --kv f16 --gpus 0 --ram-gb $RamGb `
    --ids 1 -n 0 *> $Log
Get-Content $Log | Select-String "RAM tier|experts:|replay: loop|error|closed|done" | ForEach-Object { $_.Line }
