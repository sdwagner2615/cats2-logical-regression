import logging
import subprocess
import time
from urllib.parse import urlparse


def get_rtsp_host(rtsp_url: str) -> str | None:
    try:
        parsed = urlparse(rtsp_url)
        return parsed.hostname
    except Exception as e:
        logging.error(f"Failed to parse RTSP URL: {e}")
        return None


def ping_host(host: str, timeout: int = 2) -> bool:
    """
    Returns True if host responds to ping, False otherwise
    """
    try:
        result = subprocess.run(
            ["ping", "-c", "1", "-W", str(timeout), host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return result.returncode == 0
    except Exception as e:
        logging.error(f"Ping failed with exception: {e}")
        return False


def rtsp_health_monitor(rtsp_url: str, unhealthy_callback: callable):
    host = get_rtsp_host(rtsp_url)
    if not host:
        logging.error("RTSP health monitor could not start (no host)")
        return

    logging.info(f"RTSP health monitor started for host: {host}")
    while True:
        if not ping_host(host):
            logging.error(f"RTSP host {host} is unreachable — stopping detection and closing flapper")
            unhealthy_callback()
        else:
            logging.debug(f"RTSP host {host} is reachable")
        time.sleep(60)
