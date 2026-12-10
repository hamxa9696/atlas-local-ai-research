# Test A: AMD WX3200 (Vulkan) vs CPU, using the Qwen models already installed via Ollama.
$root  = Split-Path $PSScriptRoot -Parent
$blobs = "$env:USERPROFILE\.ollama\models\blobs"
$small = "$blobs\sha256-29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104"  # qwen2.5-coder:1.5b
$big   = "$blobs\sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"  # qwen3:8b
$vk  = "$root\engine\vulkan\llama-bench.exe"
$cpu = "$root\engine\cpu\llama-bench.exe"
$out = "$root\bench\testA-results.md"
$common = @('-p','512','-n','128','-r','2','-o','md')

$runs = @(
  @{name='1.5B | AMD GPU, all layers';      exe=$vk;  args=@('-m',$small,'-dev','Vulkan1','-ngl','99')},
  @{name='1.5B | CPU, 4 threads';           exe=$cpu; args=@('-m',$small,'-t','4')},
  @{name='1.5B | CPU, 8 threads';           exe=$cpu; args=@('-m',$small,'-t','8')},
  @{name='8B | CPU, 4 threads';             exe=$cpu; args=@('-m',$big,'-t','4')},
  @{name='8B | AMD GPU 14 layers (Ollama-like)'; exe=$vk; args=@('-m',$big,'-dev','Vulkan1','-ngl','14','-t','4')},
  @{name='8B | AMD GPU 22 layers';          exe=$vk;  args=@('-m',$big,'-dev','Vulkan1','-ngl','22','-t','4')}
)
"# Test A results ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))`n" | Set-Content $out -Encoding utf8
foreach ($r in $runs) {
  "`n## $($r.name)`n" | Add-Content $out -Encoding utf8
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $res = & $r.exe @($r.args + $common) 2>$null
  if ($LASTEXITCODE -ne 0 -or -not $res) { "FAILED (exit $LASTEXITCODE)" | Add-Content $out -Encoding utf8 }
  else { $res | Add-Content $out -Encoding utf8 }
  "wall time: $([int]$sw.Elapsed.TotalSeconds) s" | Add-Content $out -Encoding utf8
}
"`nDONE" | Add-Content $out -Encoding utf8
