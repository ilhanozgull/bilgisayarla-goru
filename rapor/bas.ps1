# Raporu PDF'e basar (Edge, başlıksız/altlıksız, arka plan renkleriyle), sonra fotoğrafları küçültür.
#   rapor.pdf       hocaya verilecek sürüm; kapakta öğrenci numarası var, git'e girmez
#   rapor_depo.pdf  depodaki kopya; tek farkı kapakta öğrenci numarasının olmaması
$kok = Split-Path -Parent $MyInvocation.MyCommand.Path
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$html = (Join-Path $kok "rapor.html") -replace '\\','/'
foreach ($s in @(@("rapor.pdf", ""), @("rapor_depo.pdf", "?depo"))) {
  & $edge --headless --disable-gpu --no-pdf-header-footer --virtual-time-budget=5000 --allow-file-access-from-files "--print-to-pdf=$kok\$($s[0])" "file:///$html$($s[1])" | Out-Null
  & (Join-Path $kok "..\.venv\Scripts\python.exe") -X utf8 (Join-Path $kok "kucult.py") $s[0]
}
Get-Item "$kok\rapor*.pdf" | Select-Object Name, Length, LastWriteTime
