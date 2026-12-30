$ErrorActionPreference='Stop'
$env:TEMP=$env:TMP=(Resolve-Path code).Path
Add-Type -TypeDefinition (Get-Content code/w.cs -Raw) -ReferencedAssemblies System.IO.Compression,System.IO.Compression.FileSystem,System.Core
[W]::Run("")
[W]::Match()
$pathRows=Import-Csv tables/path.csv
$eventRows=Import-Csv tables/events.csv
$pathRows | Group-Object label | ForEach-Object {
 $key=$_.Name
 $branch=$_.Group
 $right=$branch[0]
 $ev=@($eventRows | Where-Object label -eq $key)
 $flip=$ev | Where-Object event -eq flip
 $st=$branch | Where-Object attracting -eq True | Sort-Object {[double]$_.min} | Select-Object -First 1
 $limit=if($flip){[Math]::Min([double]$flip.min,[double]$ev[-1].min)}
 [pscustomobject]@{label=$key;q=$key.Length;right_min=$right.min;i=$right.i;x=$right.x;r=$right.r;lower=$ev[-1].gamma;angle_zero=($ev|Where-Object event -eq angle).gamma;flip=$flip.gamma;trace_zero=($ev|Where-Object event -eq trace).gamma;stable_sample=$st.min;sample_gamma=$st.gamma;stable_limit=$limit}
} | Export-Csv tables/summary.csv -NoTypeInformation -Encoding ascii

