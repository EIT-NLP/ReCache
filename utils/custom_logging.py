from pathlib import Path
from loguru import logger
from datetime import datetime
import os

is_configured = False

def setup_logging(base_log_path: str = "logs") -> None:
    """Setup logging with one file per run in a single directory"""
    global is_configured
    if is_configured:
        return
    
    # Create logs directory if it doesn't exist
    log_dir = Path(base_log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create log file name with date and timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = log_dir / f"run_{timestamp}.log"
    
    # Configure format
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    # Remove default handler
    logger.remove()
    
    # Add file handler
    logger.add(
        str(log_file),
        format=log_format,
        level="DEBUG",
    )
    
    # Add console handler
    logger.add(
        "sys.stdout",
        format=log_format,
        level="INFO",
        colorize=True,
    )

    # Clean up old logs (compress logs older than retention_days)
    retention_days = 7  # Adjust as needed
    cleanup_old_logs(log_dir, retention_days)

    is_configured = True

def cleanup_old_logs(log_dir: Path, retention_days: int):
    """Compress logs by date into zip files after retention period"""
    import shutil
    from datetime import datetime, timedelta
    import zipfile
    
    cutoff_date = datetime.now() - timedelta(days=retention_days)
    
    # Group log files by date
    log_files = {}
    for log_file in log_dir.glob("run_*.log"):
        try:
            # Extract date from filename (first 10 characters after "run_")
            date_str = log_file.name[4:14]  # "run_2024-01-01_..."
            log_date = datetime.strptime(date_str, "%Y-%m-%d")
            
            if log_date < cutoff_date:
                log_files.setdefault(date_str, []).append(log_file)
        except (ValueError, IndexError):
            continue
    
    # Compress logs by date
    for date_str, files in log_files.items():
        if files:
            zip_path = log_dir / f"{date_str}.zip"
            if not zip_path.exists():  # Only create if zip doesn't exist
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    for file in files:
                        zipf.write(file, file.name)
                        # Remove original log file after adding to zip
                        file.unlink()