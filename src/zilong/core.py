import logging
import os
from pathlib import Path
import threading
import time

from gguf import GGUFReader

from .override import get_override_rules
from .pruner import prune_model_with_report
from .tracker import MetricsTracker
from .wrapper import LlamaServerWrapper

logger = logging.getLogger("main")


# sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
def drop_file_cache(path: str):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.path.getsize(path)
        os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def check_numa(model) -> None | tuple[list[str], list[str]]:
    path = "/sys/devices/system/node/has_cpu"
    try:
        with open(path, "r") as f:
            content = f.read().strip()
    except FileNotFoundError:
        logger.debug("NUMA information not found; skipping numactl setup")
        return None

    if content == "0":
        return None
    elif content == "0-1":
        # TODO: determine physical core indices more accurately
        cpu_count = os.cpu_count() or 1
        half = max(cpu_count // 2, 1)
        numactl_cmd = [
            "numactl",
            f"--physcpubind=0-{half - 1}",
            "--interleave=all",
        ]
        numa_args = ["--numa", "numactl", "-t", str(half)]
        drop_file_cache(model)
        return numactl_cmd, numa_args
    else:
        raise ValueError("Systems with more than 2 NUMA nodes are not supported yet")


def check_model(model_path: str):
    if not os.path.isfile(model_path):
        msg = f"Model file does not exist: {model_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    if "00001" in model_path:
        msg = (
            "Only single-file GGUF models are supported right now. "
            "You can merge shards with scripts/gguf_merge.sh."
        )
        logger.error(msg)
        raise ValueError(msg)
    logger.info(f"Using model: {model_path}")


def run(args, other):
    model, ctx_size, kv_offload = args.model, args.ctx_size, not args.no_kv_offload
    log_to_file = not getattr(args, "no_log_file", False)
    enable_counter = getattr(args, "enable_counter", False)

    bin_path = "llama.cpp/build/bin/llama-server"
    work_dir = Path.cwd()
    host = "127.0.0.1"
    port = 8080

    check_model(model)

    logger.info("Searching for the best configuration...")
    reader = GGUFReader(model)
    ot_args = get_override_rules(reader, ctx_size, kv_offload)

    if args.disable_numa:
        logger.info("NUMA is disabled; llama-server will start without numactl")
        numactl_cmd, numa_args = None, []
    else:
        numa_result = check_numa(model)
        numactl_cmd, numa_args = numa_result if numa_result else (None, [])

    if enable_counter:
        logger.info("MoE activation counter enabled")

    if "--metrics" not in other:
        other.append("--metrics")
    if os.getenv("ZILONG_DEBUG") == "1":
        other.append("-v")

    current_model = model
    pruning_done = False
    threshold = args.prune_threshold

    while True:
        final_args = (
            ["--model", current_model]
            + ["--ctx-size", str(ctx_size)]
            + ot_args
            + other
            + numa_args
        )

        wrapper = LlamaServerWrapper(
            bin_path=bin_path,
            work_dir=work_dir,
            numactl=numactl_cmd,
            host=host,
            port=port,
            log_to_file=log_to_file,
            enable_counter=enable_counter,
        )

        tracker = None
        try:
            if log_to_file:
                logger.info(f"Starting llama-server... logs will be written to: {wrapper.log_path}")
            else:
                logger.info("Starting llama-server... logs will be printed to the current terminal")
                time.sleep(1)

            pid = wrapper.start(final_args, timeout=3600)
            if pid < 0:
                logger.error("Failed to start llama-server")
                raise RuntimeError("Failed to start llama-server")

            logger.info("Startup successful, listening on http://127.0.0.1:8080 (key: sk-1234)")
            if not pruning_done and threshold > 0:
                stop_event = threading.Event()

                def on_threshold(tokens):
                    logger.info(f"Pruning threshold reached ({tokens} tokens). Stopping server...")
                    stop_event.set()

                tracker = MetricsTracker(
                    threshold=threshold, on_threshold_reached=on_threshold
                )
                tracker.start()

                # Main wait loop
                while wrapper.is_running() and not stop_event.is_set():
                    time.sleep(5)

                if stop_event.is_set():
                    # Threshold reached; stop the server
                    wrapper.stop()
                    tracker.stop()
                    time.sleep(3)  # Wait for activation files to be flushed
                    # Run pruning
                    logger.info("Starting expert pruning...")
                    try:
                        new_model_path = prune_model_with_report(
                            current_model,
                            report_dir=".",
                            coverage=args.prune_coverage,
                        )
                        current_model = new_model_path
                        pruning_done = True
                        logger.info(f"Pruning complete. New model path: {current_model}")
                    except Exception as e:
                        logger.error(f"Pruning failed: {e}")
                        break

                    continue  # Restart loop with the new model
            else:
                # Normal serving mode
                while wrapper.is_running():
                    time.sleep(10)

            break  # Exit loop normally
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            break
        finally:
            if tracker:
                tracker.stop()
            try:
                wrapper.stop()
            except Exception:
                logger.exception("Error while stopping child process")
