param(
    [Parameter(Position=0)]
    [string]$Command = "dev"
)

$Root = $PSScriptRoot

switch ($Command) {
    "install" {
        Write-Host "Installing Python dependencies..." -ForegroundColor Cyan
        python -m pip install -r requirements.txt
        Write-Host "Installing Node dependencies..." -ForegroundColor Cyan
        Push-Location "$Root\frontend"
        npm install
        Pop-Location
    }
    "backend" {
        Write-Host "Starting backend on port 8000..." -ForegroundColor Cyan
        python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
    }
    "frontend" {
        Write-Host "Starting frontend on port 5173..." -ForegroundColor Cyan
        Push-Location "$Root\frontend"
        npm run dev
        Pop-Location
    }
    "dev" {
        Write-Host "Starting backend (port 8000) + frontend (port 5173)..." -ForegroundColor Cyan

        # Backend: python -m uvicorn (works regardless of PATH)
        $backend = Start-Process -NoNewWindow -PassThru `
            -FilePath "python" `
            -ArgumentList "-m", "uvicorn", "backend.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000" `
            -WorkingDirectory $Root

        # Frontend: run npm via cmd.exe so .cmd scripts work on Windows
        $frontend = Start-Process -NoNewWindow -PassThru `
            -FilePath "cmd.exe" `
            -ArgumentList "/c", "npm run dev" `
            -WorkingDirectory "$Root\frontend"

        Write-Host "Backend PID $($backend.Id) | Frontend PID $($frontend.Id)" -ForegroundColor Green
        Write-Host "Press Ctrl+C to stop both..." -ForegroundColor Green

        $pids = @($backend.Id, $frontend.Id) | Where-Object { $_ -and $_ -ne 0 }
        try {
            Wait-Process -Id $pids
        } finally {
            $pids | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
        }
    }
    default {
        Write-Host "Usage: .\dev.ps1 [dev|install|backend|frontend]" -ForegroundColor Yellow
    }
}
