import cv2
import json
from pathlib import Path
import numpy as np

from shapely.geometry import Polygon, box

from scipy.optimize import linear_sum_assignment

def load_parking_slots(
    slots_path,
    frame_width,
    frame_height
):
    """
    Load parking slot polygons from a JSON file.

    Returns:
        list[np.ndarray]: Parking slot polygons.
    """

    slots_path = Path(slots_path)

    if not slots_path.exists():
        raise FileNotFoundError(
            f"Parking slots file not found: {slots_path}"
        )

    with open(slots_path, "r", encoding="utf-8") as file:
        slot_data = json.load(file)

    # Check video frame dimensions
    if (
        slot_data["frame_width"] != frame_width
        or slot_data["frame_height"] != frame_height
    ):
        raise ValueError(
            "Parking slot dimensions do not match the video frame. "
            f"Saved: {slot_data['frame_width']}x{slot_data['frame_height']}, "
            f"Current: {frame_width}x{frame_height}"
        )

    polygons = slot_data["polygons"]

    if not polygons:
        raise ValueError("No parking slots found in the JSON file.")

    parking_slots = []

    for index, polygon in enumerate(polygons):

        if len(polygon) < 3:
            raise ValueError(
                f"Slot {index + 1} has fewer than 3 points."
            )

        polygon_array = np.array(
            polygon,
            dtype=np.int32
        ).reshape((-1, 1, 2))

        parking_slots.append(polygon_array)

    print(f"{len(parking_slots)} parking slot(s) loaded successfully.")

    return parking_slots




def calculate_overlap_ratio(vehicle_box, parking_slot):
    """
    Calculate how much of the vehicle bounding box
    overlaps with a parking slot.

    Returns:
        float: Overlap ratio between 0.0 and 1.0.
    """

    x1, y1, x2, y2 = vehicle_box

    vehicle_polygon = box(x1, y1, x2, y2)

    slot_polygon = Polygon(
        parking_slot.reshape(-1, 2)
    )

    if vehicle_polygon.area == 0 or not slot_polygon.is_valid:
        return 0.0

    intersection_area = vehicle_polygon.intersection(slot_polygon).area #calculate intersection area between vehicle and parking slot

    overlap_ratio = intersection_area / vehicle_polygon.area

    return overlap_ratio


def match_vehicle_to_slot(vehicle_box, parking_slots, threshold=0.20):
    """
    Match a vehicle to the parking slot with the highest
    overlap ratio.

    Returns:
        int | None: Matched parking slot index.
    """

    best_slot_index = None # en yüksek overlap oranına sahip park yeri indeksini saklamak için değişken
    best_overlap = 0.0 #şimdiye kadar bulunan en yüksek overlap oranını saklamak için değişken

    for slot_index, parking_slot in enumerate(parking_slots):
        overlap = calculate_overlap_ratio(
            vehicle_box,
            parking_slot
        )

        if overlap > best_overlap:
            best_overlap = overlap
            best_slot_index = slot_index

    if best_overlap >= threshold:
        return best_slot_index

    return None


def match_vehicles_to_slots(
    vehicle_boxes,
    parking_slots,
    threshold=0.20
):
    """
    Match multiple vehicles to parking slots using
    the Hungarian Algorithm.

    Each vehicle can match at most one slot.
    Each parking slot can match at most one vehicle.

    Returns:
        list[int | None]: Matched slot index for each vehicle.
    """

    vehicle_count = len(vehicle_boxes)
    slot_count = len(parking_slots)

    if vehicle_count == 0:
        return []

    # Create a score matrix.
    # Extra columns represent unmatched vehicles.
    score_matrix = np.zeros(
        (vehicle_count, slot_count + vehicle_count),
        dtype=float
    )

    # Calculate overlap scores.
    for vehicle_index, vehicle_box in enumerate(vehicle_boxes):
        for slot_index, parking_slot in enumerate(parking_slots):

            overlap = calculate_overlap_ratio(
                vehicle_box,
                parking_slot
            )

            if overlap >= threshold:
                score_matrix[vehicle_index, slot_index] = overlap

    # Find the assignment with maximum total overlap.
    row_indices, col_indices = linear_sum_assignment(
        -score_matrix
    )

    # Store the results.
    assignments = [None] * vehicle_count

    for vehicle_index, slot_index in zip(row_indices, col_indices):

        if slot_index < slot_count:
            overlap = score_matrix[vehicle_index, slot_index]

            if overlap >= threshold:
                assignments[vehicle_index] = int(slot_index)

    return assignments