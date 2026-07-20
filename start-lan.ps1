[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8088,

    [string]$AccessCode,

    [string]$SslCertFile,

    [string]$SslKeyFile,

    [string]$ShareHost,

    [switch]$OpenFirewall,

    [switch]$RemoveFirewall,

    [switch]$NoBrowser,

    [ValidateRange(5, 3600)]
    [int]$ReadyTimeoutSec = 900
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

function New-LanAccessCode {
    # 18 random bytes provide 144 bits of entropy. Base64url keeps the code easy
    # to paste into the browser without introducing punctuation such as + or /.
    $randomBytes = New-Object byte[] 18
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $generator.GetBytes($randomBytes)
    }
    finally {
        $generator.Dispose()
    }

    return [Convert]::ToBase64String($randomBytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
}

function Test-PrivateIPv4 {
    param([Parameter(Mandatory = $true)][System.Net.IPAddress]$Address)

    if ($Address.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) {
        return $false
    }

    $octets = $Address.GetAddressBytes()
    return (
        $octets[0] -eq 10 -or
        ($octets[0] -eq 172 -and $octets[1] -ge 16 -and $octets[1] -le 31) -or
        ($octets[0] -eq 192 -and $octets[1] -eq 168)
    )
}

function Get-LanCandidates {
    $ipCommand = Get-Command Get-NetIPAddress -ErrorAction SilentlyContinue
    if ($null -eq $ipCommand) {
        return @(
            [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
                Where-Object { Test-PrivateIPv4 -Address $_ } |
                Sort-Object -Property IPAddress -Unique |
                ForEach-Object {
                    [pscustomobject]@{
                        IPAddress       = $_.ToString()
                        InterfaceAlias  = 'Unknown interface'
                        InterfaceIndex  = [int]::MaxValue
                        NetworkCategory = 'Unknown'
                        HasDefaultRoute = $false
                        IsPhysical      = $false
                        RouteCost       = [int]::MaxValue
                    }
                }
        )
    }

    $adaptersByIndex = @{}
    if ($null -ne (Get-Command Get-NetAdapter -ErrorAction SilentlyContinue)) {
        foreach ($adapter in @(Get-NetAdapter -ErrorAction SilentlyContinue)) {
            $adaptersByIndex[[int]$adapter.ifIndex] = $adapter
        }
    }

    $profilesByIndex = @{}
    if ($null -ne (Get-Command Get-NetConnectionProfile -ErrorAction SilentlyContinue)) {
        foreach ($profile in @(Get-NetConnectionProfile -ErrorAction SilentlyContinue)) {
            $profilesByIndex[[int]$profile.InterfaceIndex] = $profile
        }
    }

    $interfaceMetrics = @{}
    if ($null -ne (Get-Command Get-NetIPInterface -ErrorAction SilentlyContinue)) {
        foreach ($interface in @(Get-NetIPInterface -AddressFamily IPv4 -ErrorAction SilentlyContinue)) {
            $interfaceMetrics[[int]$interface.InterfaceIndex] = [int]$interface.InterfaceMetric
        }
    }

    $defaultRouteCosts = @{}
    if ($null -ne (Get-Command Get-NetRoute -ErrorAction SilentlyContinue)) {
        foreach ($route in @(Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue)) {
            $interfaceIndex = [int]$route.InterfaceIndex
            $interfaceMetric = 0
            if ($interfaceMetrics.ContainsKey($interfaceIndex)) {
                $interfaceMetric = $interfaceMetrics[$interfaceIndex]
            }
            $routeCost = [int]$route.RouteMetric + $interfaceMetric
            if (-not $defaultRouteCosts.ContainsKey($interfaceIndex) -or $routeCost -lt $defaultRouteCosts[$interfaceIndex]) {
                $defaultRouteCosts[$interfaceIndex] = $routeCost
            }
        }
    }

    $candidates = foreach ($entry in @(Get-NetIPAddress -AddressFamily IPv4 -AddressState Preferred -ErrorAction Stop)) {
        $parsedAddress = $null
        if (-not [System.Net.IPAddress]::TryParse([string]$entry.IPAddress, [ref]$parsedAddress)) {
            continue
        }
        if (-not (Test-PrivateIPv4 -Address $parsedAddress)) {
            continue
        }

        $interfaceIndex = [int]$entry.InterfaceIndex
        $adapter = $adaptersByIndex[$interfaceIndex]
        if ($null -ne $adapter -and [string]$adapter.Status -ne 'Up') {
            continue
        }

        $profile = $profilesByIndex[$interfaceIndex]
        $category = if ($null -ne $profile) { [string]$profile.NetworkCategory } else { 'Unknown' }
        $hasDefaultRoute = $defaultRouteCosts.ContainsKey($interfaceIndex)
        $routeCost = if ($hasDefaultRoute) { $defaultRouteCosts[$interfaceIndex] } else { [int]::MaxValue }
        $isPhysical = $false
        if ($null -ne $adapter -and $null -ne $adapter.HardwareInterface) {
            $isPhysical = [bool]$adapter.HardwareInterface
        }

        [pscustomobject]@{
            IPAddress       = $parsedAddress.ToString()
            InterfaceAlias  = [string]$entry.InterfaceAlias
            InterfaceIndex  = $interfaceIndex
            NetworkCategory = $category
            HasDefaultRoute = $hasDefaultRoute
            IsPhysical      = $isPhysical
            RouteCost       = $routeCost
        }
    }

    return @(
        $candidates |
            Sort-Object `
                @{ Expression = { if ($_.HasDefaultRoute) { 0 } else { 1 } } },
                @{ Expression = { if ($_.IsPhysical) { 0 } else { 1 } } },
                @{ Expression = { $_.RouteCost } },
                @{ Expression = { $_.InterfaceIndex } },
                @{ Expression = { $_.IPAddress } } -Unique
    )
}

function Test-IsAdministrator {
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object System.Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Add-PrivateFirewallRule {
    param(
        [Parameter(Mandatory = $true)][int]$LocalPort,
        [Parameter(Mandatory = $true)][string]$ProgramPath
    )

    if (-not (Test-IsAdministrator)) {
        throw '-OpenFirewall requires an elevated PowerShell window. Run start-lan.cmd as Administrator, or omit -OpenFirewall. No firewall setting was changed.'
    }
    if ($null -eq (Get-Command New-NetFirewallRule -ErrorAction SilentlyContinue)) {
        throw 'Windows Firewall cmdlets are unavailable. No firewall setting was changed.'
    }

    $displayName = "Cube Audio LAN TCP $LocalPort (Private only)"
    $existing = @(Get-NetFirewallRule -DisplayName $displayName -ErrorAction SilentlyContinue)
    if ($existing.Count -gt 0) {
        if ($existing.Count -ne 1) {
            throw "More than one firewall rule is named '$displayName'. No rule was changed; inspect and remove the duplicates manually."
        }
        $rule = $existing[0]
        $portFilter = $rule | Get-NetFirewallPortFilter
        $addressFilter = $rule | Get-NetFirewallAddressFilter
        $applicationFilter = $rule | Get-NetFirewallApplicationFilter
        $profile = [string]$rule.Profile
        $programMatches = [string]::Equals(
            [string]$applicationFilter.Program,
            $ProgramPath,
            [System.StringComparison]::OrdinalIgnoreCase
        )
        $isExact = (
            [string]$rule.Enabled -eq 'True' -and
            [string]$rule.Direction -eq 'Inbound' -and
            [string]$rule.Action -eq 'Allow' -and
            $profile -eq 'Private' -and
            [string]$portFilter.Protocol -eq 'TCP' -and
            [string]$portFilter.LocalPort -eq [string]$LocalPort -and
            [string]$addressFilter.RemoteAddress -eq 'LocalSubnet' -and
            $programMatches
        )
        if (-not $isExact) {
            throw "Existing firewall rule '$displayName' does not match the required Private/TCP/LocalSubnet/program scope. No rule was changed. Remove it explicitly with -RemoveFirewall, inspect policy, then retry."
        }
        Write-Host "Verified existing least-scope firewall rule: $displayName" -ForegroundColor DarkGray
        return
    }

    $null = New-NetFirewallRule `
        -DisplayName $displayName `
        -Description 'Allows Cube Audio clients on trusted Private networks only.' `
        -Direction Inbound `
        -Action Allow `
        -Enabled True `
        -Profile Private `
        -Protocol TCP `
        -RemoteAddress LocalSubnet `
        -Program $ProgramPath `
        -LocalPort $LocalPort
    Write-Host "Added Windows Firewall rule for TCP $LocalPort on the Private profile only." -ForegroundColor Yellow
    Write-Host "This persistent rule can be removed with: .\start-lan.ps1 -Port $LocalPort -RemoveFirewall" -ForegroundColor DarkGray
}

function Remove-PrivateFirewallRule {
    param([Parameter(Mandatory = $true)][int]$LocalPort)

    if (-not (Test-IsAdministrator)) {
        throw '-RemoveFirewall requires an elevated PowerShell window. No firewall setting was changed.'
    }
    if ($null -eq (Get-Command Remove-NetFirewallRule -ErrorAction SilentlyContinue)) {
        throw 'Windows Firewall cmdlets are unavailable. No firewall setting was changed.'
    }

    $displayName = "Cube Audio LAN TCP $LocalPort (Private only)"
    $existing = @(Get-NetFirewallRule -DisplayName $displayName -ErrorAction SilentlyContinue)
    if ($existing.Count -eq 0) {
        Write-Host "No Cube Audio firewall rule exists for TCP $LocalPort." -ForegroundColor DarkGray
        return
    }
    $existing | Remove-NetFirewallRule
    Write-Host "Removed Windows Firewall rule: $displayName" -ForegroundColor Yellow
}

function Test-LocalPortInUse {
    param([Parameter(Mandatory = $true)][int]$LocalPort)

    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $attempt = $client.BeginConnect('127.0.0.1', $LocalPort, $null, $null)
        if (-not $attempt.AsyncWaitHandle.WaitOne(400)) {
            return $false
        }
        $client.EndConnect($attempt)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

function Get-PortListenerAddresses {
    param([Parameter(Mandatory = $true)][int]$LocalPort)

    if ($null -ne (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue)) {
        return @(
            Get-NetTCPConnection -State Listen -LocalPort $LocalPort -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty LocalAddress |
                Sort-Object -Unique
        )
    }

    if (Test-LocalPortInUse -LocalPort $LocalPort) {
        return @('unknown address')
    }
    return @()
}

function Stop-ProcessTree {
    param([Parameter(Mandatory = $true)][int]$RootProcessId)

    # Snapshot only descendants of the exact Uvicorn PID created by this
    # launcher. Stop children first so a model worker cannot survive an
    # exceptional parent shutdown.
    $allProcesses = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $descendants = New-Object System.Collections.Generic.List[int]
    $frontier = @($RootProcessId)
    while ($frontier.Count -gt 0) {
        $parents = @($frontier)
        $frontier = @(
            $allProcesses |
                Where-Object { [int]$_.ParentProcessId -in $parents } |
                Select-Object -ExpandProperty ProcessId
        )
        foreach ($processId in $frontier) {
            if (-not $descendants.Contains([int]$processId)) {
                $descendants.Add([int]$processId)
            }
        }
    }
    for ($index = $descendants.Count - 1; $index -ge 0; $index--) {
        Stop-Process -Id $descendants[$index] -Force -ErrorAction SilentlyContinue
    }
    Stop-Process -Id $RootProcessId -Force -ErrorAction SilentlyContinue
}

function Quote-NativeArgument {
    param([Parameter(Mandatory = $true)][string]$Value)

    # Windows file names cannot contain a quote, so surrounding the value is
    # sufficient for Python's Windows command-line parser and preserves spaces
    # and non-ASCII project/certificate paths.
    if ($Value.Contains('"')) {
        throw "A native command argument contains an unsupported quote: $Value"
    }
    return '"' + $Value + '"'
}

if ($OpenFirewall -and $RemoveFirewall) {
    throw '-OpenFirewall and -RemoveFirewall cannot be used together.'
}
if ($RemoveFirewall) {
    Remove-PrivateFirewallRule -LocalPort $Port
    exit 0
}

if (-not [string]::IsNullOrWhiteSpace($ShareHost)) {
    $ShareHost = $ShareHost.Trim()
    if ($ShareHost -notmatch '^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$') {
        throw '-ShareHost must be a DNS host name or IPv4 address without a scheme, port, path, spaces, or brackets.'
    }
}

$hasCertificate = -not [string]::IsNullOrWhiteSpace($SslCertFile)
$hasPrivateKey = -not [string]::IsNullOrWhiteSpace($SslKeyFile)
if ($hasCertificate -xor $hasPrivateKey) {
    throw '-SslCertFile and -SslKeyFile must be supplied together.'
}

$certificatePath = $null
$privateKeyPath = $null
if ($hasCertificate) {
    if (-not (Test-Path -LiteralPath $SslCertFile -PathType Leaf)) {
        throw "TLS certificate was not found: $SslCertFile"
    }
    if (-not (Test-Path -LiteralPath $SslKeyFile -PathType Leaf)) {
        throw "TLS private key was not found: $SslKeyFile"
    }
    $certificatePath = (Resolve-Path -LiteralPath $SslCertFile).Path
    $privateKeyPath = (Resolve-Path -LiteralPath $SslKeyFile).Path
}

if ([string]::IsNullOrWhiteSpace($AccessCode)) {
    $AccessCode = New-LanAccessCode
}
elseif ($AccessCode -notmatch '^[A-Za-z0-9_-]{16,128}$') {
    throw '-AccessCode must contain 16-128 Base64url characters: A-Z, a-z, 0-9, underscore, or hyphen.'
}

$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Project Python was not found: $pythonPath. Complete the README setup first."
}

$environmentPath = Join-Path $projectRoot '.env'
$environmentExamplePath = Join-Path $projectRoot '.env.example'
if (-not (Test-Path -LiteralPath $environmentPath -PathType Leaf)) {
    if (-not (Test-Path -LiteralPath $environmentExamplePath -PathType Leaf)) {
        throw 'Both .env and .env.example are missing; model configuration is unavailable.'
    }
    Copy-Item -LiteralPath $environmentExamplePath -Destination $environmentPath
    Write-Host 'Created .env from .env.example.' -ForegroundColor Yellow
}

$listenerAddresses = @(Get-PortListenerAddresses -LocalPort $Port)
if ($listenerAddresses.Count -gt 0) {
    $nonLoopbackListeners = @(
        $listenerAddresses |
            Where-Object { $_ -notin @('127.0.0.1', '::1') }
    )
    if ($nonLoopbackListeners.Count -eq 0) {
        throw "TCP port $Port is occupied by an old loopback-only service ($($listenerAddresses -join ', ')). It is not shared. Press Ctrl+C in the old window first, or run .\start-lan.ps1 -Port 8089."
    }

    throw "TCP port $Port already has a listener on $($listenerAddresses -join ', '). This launcher will not silently reuse an unknown or differently authenticated service. Stop it or choose another -Port."
}

$lanCandidates = @(Get-LanCandidates)
$scheme = if ($hasCertificate) { 'https' } else { 'http' }
$browserHost = if (-not [string]::IsNullOrWhiteSpace($ShareHost)) {
    $ShareHost
}
elseif ($hasCertificate -and $lanCandidates.Count -gt 0) {
    $lanCandidates[0].IPAddress
}
else {
    '127.0.0.1'
}
$localUrl = "${scheme}://${browserHost}:$Port/"
$readyUrl = "${scheme}://127.0.0.1:$Port/avs/ready"

Write-Host ''
Write-Host 'Cube Audio LAN sharing mode' -ForegroundColor Cyan
Write-Host "Access code: $AccessCode" -ForegroundColor Green
Write-Host 'Give this code only to people who are allowed to use the service.' -ForegroundColor DarkGray
Write-Host ''

if (-not [string]::IsNullOrWhiteSpace($ShareHost)) {
    Write-Host 'Share this certificate-matching URL with people on the same network:' -ForegroundColor Cyan
    Write-Host "  [RECOMMENDED] ${scheme}://${ShareHost}:$Port/" -ForegroundColor Green
    Write-Host 'Discovered interface addresses are listed below for routing diagnostics:' -ForegroundColor DarkGray
}

if ($lanCandidates.Count -eq 0) {
    Write-Host 'No active RFC1918 private IPv4 address was found. The service will still listen on 0.0.0.0.' -ForegroundColor Yellow
}
else {
    if ([string]::IsNullOrWhiteSpace($ShareHost)) {
        Write-Host 'Share one of these URLs with people on the same network:' -ForegroundColor Cyan
    }
    for ($index = 0; $index -lt $lanCandidates.Count; $index++) {
        $candidate = $lanCandidates[$index]
        $label = if (-not [string]::IsNullOrWhiteSpace($ShareHost)) {
            'address'
        }
        elseif ($index -eq 0) {
            'RECOMMENDED'
        }
        else {
            'candidate'
        }
        $routeLabel = if ($candidate.HasDefaultRoute) { 'default route' } else { 'no default route' }
        $adapterLabel = if ($candidate.IsPhysical) { 'physical' } else { 'virtual/VPN/unknown' }
        $shareUrl = "${scheme}://$($candidate.IPAddress):$Port/"
        Write-Host "  [$label] $shareUrl" -ForegroundColor Green
        Write-Host "      interface=$($candidate.InterfaceAlias); category=$($candidate.NetworkCategory); $routeLabel; $adapterLabel" -ForegroundColor DarkGray
    }
}

$publicCandidates = @($lanCandidates | Where-Object { $_.NetworkCategory -eq 'Public' })
if ($publicCandidates.Count -gt 0) {
    Write-Host ''
    Write-Host 'WARNING: One or more active candidate interfaces use the Windows Public network category:' -ForegroundColor Red
    foreach ($candidate in $publicCandidates) {
        Write-Host "  $($candidate.InterfaceAlias) ($($candidate.IPAddress))" -ForegroundColor Red
    }
    Write-Host 'A Private-profile firewall rule does not apply on Public networks.' -ForegroundColor Red
    Write-Host 'If and only if this network is trusted, set it to Private in Windows Settings. This launcher never changes network categories and never opens the Public profile.' -ForegroundColor Red
}

if (-not $hasCertificate) {
    Write-Host ''
    Write-Host 'Remote microphone note: browsers normally block microphone capture on a plain HTTP LAN address.' -ForegroundColor Yellow
    Write-Host 'File upload and non-microphone features still work. For remote live microphones, restart with a trusted certificate using -SslCertFile and -SslKeyFile.' -ForegroundColor Yellow
}
else {
    Write-Host ''
    Write-Host 'HTTPS is enabled. Remote browsers must trust the certificate and it must cover the shared host name or IP.' -ForegroundColor Green
    if ([string]::IsNullOrWhiteSpace($ShareHost)) {
        Write-Host 'Tip: use -ShareHost when the certificate covers a DNS name instead of the recommended IP address.' -ForegroundColor Yellow
    }
}

if ($OpenFirewall) {
    Add-PrivateFirewallRule -LocalPort $Port -ProgramPath $pythonPath
}
else {
    Write-Host ''
    Write-Host 'Windows Firewall was not changed. If trusted Private-network clients cannot connect, rerun as Administrator with -OpenFirewall.' -ForegroundColor DarkGray
}

$previousAccessCode = [Environment]::GetEnvironmentVariable('CUBE_LAN_ACCESS_CODE', 'Process')
$env:CUBE_LAN_ACCESS_CODE = $AccessCode
$previousCertificateCallback = [System.Net.ServicePointManager]::ServerCertificateValidationCallback
$serverProcess = $null
$exitCode = 1

try {
    $uvicornArguments = @(
        '-m',
        'uvicorn',
        'main:app',
        '--app-dir',
        'src',
        '--env-file',
        '.env',
        '--host',
        '0.0.0.0',
        '--port',
        [string]$Port
    )
    if ($hasCertificate) {
        $uvicornArguments += @(
            '--ssl-certfile',
            (Quote-NativeArgument -Value $certificatePath),
            '--ssl-keyfile',
            (Quote-NativeArgument -Value $privateKeyPath)
        )
        # This bypass applies only to the launcher's loopback readiness probe.
        # Remote browsers still perform normal certificate validation.
        [System.Net.ServicePointManager]::ServerCertificateValidationCallback = { $true }
    }

    Write-Host ''
    Write-Host "Starting the LAN audio workspace on 0.0.0.0:$Port ..." -ForegroundColor Cyan
    Write-Host 'Keep this window open. Press Ctrl+C to stop the service.' -ForegroundColor DarkGray

    $serverProcess = Start-Process `
        -FilePath $pythonPath `
        -ArgumentList $uvicornArguments `
        -WorkingDirectory $projectRoot `
        -NoNewWindow `
        -PassThru

    $headers = @{ 'X-Cube-Access-Code' = $AccessCode }
    $deadline = [DateTime]::UtcNow.AddSeconds($ReadyTimeoutSec)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline) {
        $serverProcess.Refresh()
        if ($serverProcess.HasExited) {
            throw "The server exited before becoming ready (exit code $($serverProcess.ExitCode))."
        }

        try {
            $null = Invoke-RestMethod -Uri $readyUrl -Method Get -Headers $headers -TimeoutSec 3
            $ready = $true
            break
        }
        catch {
            Start-Sleep -Milliseconds 750
        }
    }

    if (-not $ready) {
        throw "The service did not become ready within $ReadyTimeoutSec seconds. Review the model startup output above."
    }

    Write-Host "Service is ready: $localUrl" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $localUrl
    }

    Wait-Process -Id $serverProcess.Id
    $serverProcess.Refresh()
    $exitCode = $serverProcess.ExitCode
}
finally {
    [System.Net.ServicePointManager]::ServerCertificateValidationCallback = $previousCertificateCallback
    [Environment]::SetEnvironmentVariable('CUBE_LAN_ACCESS_CODE', $previousAccessCode, 'Process')

    if ($null -ne $serverProcess) {
        $serverProcess.Refresh()
        if (-not $serverProcess.HasExited) {
            Stop-ProcessTree -RootProcessId $serverProcess.Id
        }
    }
}

exit $exitCode
