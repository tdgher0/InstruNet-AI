param(
    [Parameter(Mandatory)]
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$project = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')
$releasePaths = @(
    'app.py', 'app_pages', 'assets', 'instrunet', 'tests', 'evaluation',
    '.streamlit/config.toml', '.github/workflows/ci.yml', '.github/scripts/build-release.ps1',
    '.gitignore', 'README.md', 'requirements.txt', 'SECURITY.md'
)

$files = @(git -C $project ls-tree -r --name-only HEAD -- $releasePaths)
if ($LASTEXITCODE -ne 0) { throw 'Could not list the release files in Git.' }
$unexpected = $files | Where-Object {
    $_ -notmatch '\.(py|md|json|toml|txt|webp|yml|ps1)$' -and $_ -ne '.gitignore'
}
if ($unexpected) { throw "Unexpected file type in release paths: $($unexpected -join ', ')" }
if ($files | Where-Object { $_ -match '(^|/)(?:\.env(?:\.|$)|secrets\.toml$|__pycache__/)' }) {
    throw 'A local-only file was found in the release paths.'
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$zip = Join-Path $OutputDirectory 'InstruNet-AI-source.zip'
git -C $project archive --format=zip --prefix=InstruNet-AI/ -o $zip HEAD -- $releasePaths
if ($LASTEXITCODE -ne 0) { throw 'Could not create the source archive.' }
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
"$hash  InstruNet-AI-source.zip" | Set-Content -Encoding ascii -LiteralPath (
    Join-Path $OutputDirectory 'SHA256SUMS.txt'
)
