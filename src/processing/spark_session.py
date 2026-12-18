"""SparkSession factory configured cleanly for local AdPulse development.

Key local-development adjustments:
- Sets PYSPARK_PYTHON / PYSPARK_DRIVER_PYTHON to the active interpreter so
  Spark workers use `.venv` instead of a global Python installation.
- Normalizes JAVA_HOME (and locates Eclipse Temurin JDK 17 on Windows if an
  existing shell session has not refreshed its environment variables yet).
- Sets `spark.sql.shuffle.partitions` to 4 (instead of the cluster default 200)
  so local aggregations run quickly without 200 tiny overhead tasks.
"""

import logging
import os
from pathlib import Path
import shutil
import sys

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def _ensure_java_home() -> None:
    """Ensure JAVA_HOME points to a usable JDK for PySpark."""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        cleaned = java_home.rstrip("\\/")
        if Path(cleaned, "bin", "java.exe").exists() or Path(cleaned, "bin", "java").exists():
            os.environ["JAVA_HOME"] = cleaned
            return

    if shutil.which("java") is not None:
        return

    # Common Windows install location used by Eclipse Temurin JDK 17 via winget.
    adoptium_dir = Path(r"C:\Program Files\Eclipse Adoptium")
    if adoptium_dir.exists():
        candidates = sorted(adoptium_dir.glob("jdk-17*"), reverse=True)
        for candidate in candidates:
            if (candidate / "bin" / "java.exe").exists():
                os.environ["JAVA_HOME"] = str(candidate)
                os.environ["PATH"] = f"{candidate / 'bin'};{os.environ.get('PATH', '')}"
                logger.info("Detected JDK 17 for this session: %s", candidate)
                return

    raise RuntimeError(
        "Java JDK 11 or 17 was not found. Install Eclipse Temurin JDK 17 and "
        "set JAVA_HOME before running PySpark."
    )


def has_hadoop_winutils() -> bool:
    """Return True if native Hadoop writing should work on the current OS."""
    if os.name != "nt":
        return True
    hadoop_home = os.environ.get("HADOOP_HOME")
    if not hadoop_home:
        return False
    return Path(hadoop_home, "bin", "winutils.exe").exists()


def create_spark_session(
    app_name: str = "AdPulse",
    master: str = "local[*]",
    shuffle_partitions: int = 4,
    driver_memory: str = "2g",
    enable_ui: bool = False,
) -> SparkSession:
    """Create and configure a local PySpark session.

    NOTE: Running in `local[*]` mode uses multiple CPU threads on one machine.
    It demonstrates PySpark's DataFrame API and distributed execution model,
    but does NOT prove cluster-scale throughput over billions of rows.
    """
    _ensure_java_home()

    # Keep driver and Python worker processes pinned to the active virtual environment.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.driver.memory", driver_memory)
        .config("spark.ui.enabled", "true" if enable_ui else "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    logger.info(
        "Started SparkSession | version=%s | master=%s | defaultParallelism=%d",
        spark.version,
        master,
        spark.sparkContext.defaultParallelism,
    )
    return spark
