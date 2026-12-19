"""T1.2: Live video display and controls."""

from pathlib import Path
from collections import deque
from datetime import datetime
import time
import cv2


def run_live_loop(
    source,
    window_name="AR Word Search - Live",
    snapshot_dir="data/snapshots",
    image_delay_ms=500,
    processors=None
):
    """Display frames with FPS, stage timings and keyboard controls.

    Keys:
        Q or ESC: Exit
        P: Pause / Resume
        S: Save snapshot
    """

    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    info = source.get_info()
    mode = info.get("mode")

    source_fps = info.get("fps", 0)

    if source_fps and source_fps > 0:
        frame_period_ms = 1000.0 / source_fps
    else:
        frame_period_ms = 33.33

    frame_intervals = deque(maxlen=30)
    processing_times = deque(maxlen=30)

    previous_frame_time = None
    last_raw_frame = None
    last_display_frame = None

    frame_count = 0
    snapshot_paths = []
    paused = False

    processors = processors or {}

    start_time = time.perf_counter()

    print("Starting live loop...")
    print("Source mode:", mode)
    print("Controls: Q=Exit | P=Pause | S=Snapshot")

    try:

        while True:

            if not paused:

                loop_start = time.perf_counter()

                # Read frame
                read_start = time.perf_counter()
                success, frame = source.read()
                read_ms = (
                    time.perf_counter() - read_start
                ) * 1000

                if not success:
                    print("End of source or frame unavailable.")
                    break

                last_raw_frame = frame.copy()
                display_frame = frame.copy()

                # Execute optional processing stages
                stage_times = {}

                for stage_name, processor in processors.items():

                    stage_start = time.perf_counter()

                    result = processor(display_frame)

                    stage_times[stage_name] = (
                        time.perf_counter() - stage_start
                    ) * 1000

                    if result is not None:
                        display_frame = result

                # Ensure display has three channels
                if display_frame.ndim == 2:
                    display_frame = cv2.cvtColor(
                        display_frame,
                        cv2.COLOR_GRAY2BGR
                    )

                if display_frame.ndim == 3 and display_frame.shape[2] == 4:
                    display_frame = cv2.cvtColor(
                        display_frame,
                        cv2.COLOR_BGRA2BGR
                    )

                total_ms = (
                    time.perf_counter() - loop_start
                ) * 1000

                frame_count += 1

                # Rolling FPS calculation
                now = time.perf_counter()

                if previous_frame_time is not None:
                    interval = now - previous_frame_time

                    if interval > 0:
                        frame_intervals.append(interval)

                previous_frame_time = now

                fps = (
                    len(frame_intervals) / sum(frame_intervals)
                    if frame_intervals else 0
                )

                processing_times.append(total_ms)

                # Draw information
                display_frame = display_frame.copy()

                lines = [
                    f"FPS: {fps:.1f}",
                    f"Read Time: {read_ms:.2f} ms",
                    f"Total Processing: {total_ms:.2f} ms"
                ]

                for stage_name, stage_ms in stage_times.items():
                    lines.append(
                        f"{stage_name}: {stage_ms:.2f} ms"
                    )

                for index, line in enumerate(lines):

                    cv2.putText(
                        display_frame,
                        line,
                        (15, 30 + index * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )

                last_display_frame = display_frame.copy()

            else:

                if last_display_frame is None:
                    break

                display_frame = last_display_frame.copy()

                cv2.putText(
                    display_frame,
                    "PAUSED",
                    (15, display_frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )

            cv2.imshow(window_name, display_frame)

            # Preserve file playback speed
            if paused:
                delay = 30

            elif mode == "camera":
                delay = 1

            elif mode == "images":
                delay = max(
                    1,
                    int(image_delay_ms - total_ms)
                )

            else:
                delay = max(
                    1,
                    int(frame_period_ms - total_ms)
                )

            key = cv2.waitKey(delay) & 0xFF

            # Exit
            if key == ord("q") or key == 27:
                print("Exit requested.")
                break

            # Pause / Resume
            elif key == ord("p"):
                paused = not paused
                print("Paused." if paused else "Resumed.")

            # Save original snapshot
            elif key == ord("s") and last_raw_frame is not None:

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                snapshot_path = (
                    snapshot_dir / f"snapshot_{timestamp}.png"
                )

                saved = cv2.imwrite(
                    str(snapshot_path),
                    last_raw_frame
                )

                if saved:
                    snapshot_paths.append(str(snapshot_path))
                    print("Snapshot saved:", snapshot_path)
                else:
                    print("Snapshot save failed.")

    finally:

        source.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time

    average_processing_ms = (
        sum(processing_times) / len(processing_times)
        if processing_times else 0
    )

    results = {
        "frames_processed": frame_count,
        "elapsed_seconds": round(elapsed, 2),
        "average_session_fps": round(
            frame_count / elapsed if elapsed > 0 else 0, 2
        ),
        "average_processing_ms": round(
            average_processing_ms, 2
        ),
        "snapshots_saved": len(snapshot_paths),
        "snapshot_paths": snapshot_paths
    }

    print("\nLive Loop Results:")
    for key, value in results.items():
        print(f"{key}: {value}")

    return results
