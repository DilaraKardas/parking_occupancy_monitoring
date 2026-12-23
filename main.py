import time
import cv2
import torch
from core.settings import PARKING_SLOTS_PATH
from services.parking_matcher import (
    load_parking_slots,
    match_vehicles_to_slots,
    calculate_overlap_ratio,
)

from core.settings import (
    OUTPUT_PATH,
    DEVICE,
    WARMUP_FRAMES,
    BENCHMARK_FRAMES,
    VEHICLE_CLASSES,
    VIDEO_PATH,
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    MODEL_IOU,
    IMGSZ,
)
from services.detector import load_model, run_inference
from utils.video_utils import (
    sync_device,
    draw_fps,
    open_video_info,
    save_benchmark_results,
)

def main():
    cap = None
    video_writer = None
    latencies = []
    measured_frame_numbers = []
    frame_count = 0
    smoothed_fps = 0.0

    try:
        print(f"Device: {DEVICE}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("GPU unavailable. Using CPU.")

        fps, width, height, total_frames = open_video_info(VIDEO_PATH)
        parking_slots = load_parking_slots(
            PARKING_SLOTS_PATH,
            width,
            height,
        )
        print(f"Video: {width}x{height} at {fps:.2f} FPS")

        # load the detection model
        detection_model = load_model()

        cap = cv2.VideoCapture(str(VIDEO_PATH))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open: {VIDEO_PATH}")

        video_writer = cv2.VideoWriter(
            str(OUTPUT_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not video_writer.isOpened():
            raise RuntimeError(f"Could not create output: {OUTPUT_PATH}")

        print("Starting video processing...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            should_measure = (
                frame_count >= WARMUP_FRAMES
                and len(latencies) < BENCHMARK_FRAMES
            )

            if should_measure:
                sync_device()

            frame_start = time.perf_counter()

            # OpenCV BGR -> RGB conversion
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # call the inference function to get predictions for the current frame
            result = run_inference(frame_rgb, detection_model)

            # if frame_count == 1:
            #     predictor = detection_model.model.predictor

            #     print("Configured vehicle classes:", list(VEHICLE_CLASSES))
            #     print("Actual predictor classes:", predictor.args.classes)

            sync_device()
            elapsed = time.perf_counter() - frame_start

            if should_measure:
                latencies.append(elapsed)
                measured_frame_numbers.append(frame_count + 1)

            instant_fps = 1.0 / max(elapsed, 1e-9)
            smoothed_fps = (
                instant_fps
                if smoothed_fps == 0
                else 0.1 * instant_fps + 0.9 * smoothed_fps
            )

            # Collect vehicle detections
            vehicle_detections = []
            vehicle_boxes = []

            for prediction in result.object_prediction_list:
                class_id = int(prediction.category.id)

                if class_id not in VEHICLE_CLASSES:
                    continue


                x1, y1, x2, y2 = map(int, prediction.bbox.to_xyxy())

                vehicle_boxes.append((x1, y1, x2, y2))
                vehicle_detections.append(prediction)


            # Match all vehicles to parking slots
            assignments = match_vehicles_to_slots(
                vehicle_boxes,
                parking_slots,
            )

            # Determine parking slot occupancy
            slot_occupied = [False] * len(parking_slots)

            for slot_index in assignments:
                if slot_index is not None:
                    slot_occupied[slot_index] = True


            # Draw parking slot overlays
            overlay = frame.copy()

            for slot_index, polygon in enumerate(parking_slots):
                if slot_occupied[slot_index]:
                    color = (0, 0, 255)  # Red: Occupied
                else:
                    color = (0, 255, 0)  # Green: Free

                cv2.fillPoly(overlay, [polygon], color)

            cv2.addWeighted(
                overlay,
                0.25,
                frame,
                0.75,
                0,
                frame,
            )


            # Draw parking slot borders and labels
            for slot_index, polygon in enumerate(parking_slots):

                if slot_occupied[slot_index]:
                    color = (0, 0, 255)
                    status = "Occupied"
                else:
                    color = (0, 255, 0)
                    status = "Free"

                cv2.polylines(
                    frame,
                    [polygon],
                    isClosed=True,
                    color=color,
                    thickness=2,
                )

                moments = cv2.moments(polygon)

                if moments["m00"] != 0:
                    center_x = int(moments["m10"] / moments["m00"])
                    center_y = int(moments["m01"] / moments["m00"])

                    label = f"Slot {slot_index + 1}: {status}"

                    cv2.putText(
                        frame,
                        label,
                        (center_x - 55, center_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        2,
                        cv2.LINE_AA,
                    )


            # Draw vehicle bounding boxes and labels
            vehicle_count = len(vehicle_detections)

            for prediction, slot_index, vehicle_box in zip(
                vehicle_detections,
                assignments,
                vehicle_boxes,
            ):

                x1, y1, x2, y2 = map(int, prediction.bbox.to_xyxy())

                score = float(prediction.score.value)
                class_name = prediction.category.name


                                # Draw vehicle bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                # Calculate overlap with every parking slot
                overlap_scores = [
                    calculate_overlap_ratio(vehicle_box, slot)
                    for slot in parking_slots
                ]

                best_slot_index = max(
                    range(len(overlap_scores)),
                    key=overlap_scores.__getitem__,
                )

                best_overlap = overlap_scores[best_slot_index]

                # Prepare vehicle label
                if slot_index is not None:
                    assigned_overlap = overlap_scores[slot_index]

                    label = (
                        f"{class_name}: {score:.2f} | "
                        f"Slot {slot_index + 1} | "
                        f"Overlap: {assigned_overlap:.2f}"
                    )
                else:
                    label = (
                        f"{class_name}: {score:.2f} | "
                        f"No slot | "
                        f"Best: S{best_slot_index + 1} "
                        f"({best_overlap:.2f})"
                    )



                font = cv2.FONT_HERSHEY_SIMPLEX
                scale, thickness = 0.5, 1

                (text_w, text_h), baseline = cv2.getTextSize(
                    label,
                    font,
                    scale,
                    thickness,
                )

                label_top = max(0, y1 - text_h - baseline - 4)

                cv2.rectangle(
                    frame,
                    (x1, label_top),
                    (x1 + text_w + 4, y1),
                    (255, 255, 0),
                    -1,
                )

                text_y = max(text_h + 2, y1 - baseline - 2)

                cv2.putText(
                    frame,
                    label,
                    (x1 + 2, text_y),
                    font,
                    scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )

            # Parking slot visualization
            overlay = frame.copy()

            # Fill parking slots with occupancy colors
            for slot_index, polygon in enumerate(parking_slots):
                if slot_occupied[slot_index]:
                    color = (0, 0, 255)  # Red: Occupied
                else:
                    color = (0, 255, 0)  # Green: Free

                cv2.fillPoly(overlay, [polygon], color)

            # Apply transparency
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            # Draw slot borders and labels
            for slot_index, polygon in enumerate(parking_slots):
                if slot_occupied[slot_index]:
                    color = (0, 0, 255)
                    status = "Occupied"
                else:
                    color = (0, 255, 0)
                    status = "Free"

                # Draw polygon border
                cv2.polylines(
                    frame,
                    [polygon],
                    isClosed=True,
                    color=color,
                    thickness=2,
                )

                # Calculate polygon center for text placement
                moments = cv2.moments(polygon)

                if moments["m00"] != 0:
                    center_x = int(moments["m10"] / moments["m00"])
                    center_y = int(moments["m01"] / moments["m00"])

                    label = f"Slot {slot_index + 1}: {status}"

                    cv2.putText(
                        frame,
                        label,
                        (center_x - 55, center_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        2,
                        cv2.LINE_AA,
                    )    

            draw_fps(frame, smoothed_fps)
            video_writer.write(frame)
            frame_count += 1

            print(
                f"\rFrames: {frame_count}/{total_frames} | "
                f"Vehicles: {vehicle_count} | "
                f"Benchmark: {len(latencies)}/{BENCHMARK_FRAMES}",
                end="",
                flush=True,
            )

        print("\nVideo processing finished.")

    except KeyboardInterrupt:
        print("\nProcessing interrupted.")
    except Exception as error:
        print(f"\nError ({type(error).__name__}): {error}")
    finally:
        if cap is not None:
            cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()

        if latencies:
            save_benchmark_results(latencies, measured_frame_numbers, len(latencies))
        else:
            print("No benchmark frames were measured.")

        print(f"Output video: {OUTPUT_PATH}")
        print("Video resources released.")

if __name__ == "__main__":
    main()