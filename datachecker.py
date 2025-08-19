import os
import json
import math
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from tqdm import tqdm

# ------------------------ Visualization Functions ------------------------


def get_convex_hull(points):
    """
    Computes the convex hull and reorders points to start from the longest edge.

    Args:
        points (list of (x, y)): List of (x, y) tuples or np.array shape (N, 2)

    Returns:
        list of (x, y): Convex hull points starting from the first point of the longest edge.
    """
    pts = np.array(points)
    if len(pts) < 3:
        return list(pts)

    try:
        hull = ConvexHull(pts)
        hull_pts = [tuple(pts[i]) for i in hull.vertices]

        # Find the longest edge (adjacent pair)
        max_len = -1
        max_index = 0
        for i in range(len(hull_pts)):
            p1 = np.array(hull_pts[i])
            p2 = np.array(hull_pts[(i + 1) % len(hull_pts)])
            dist = np.linalg.norm(p1 - p2)
            if dist > max_len:
                max_len = dist
                max_index = (i + 1) % len(hull_pts)

        # Rotate list to start from the longest edge
        hull_pts = hull_pts[max_index:] + hull_pts[:max_index]
        return hull_pts

    except Exception:
        return list(pts)

def get_segment_covering_all_points(points):
    if not points:
        raise ValueError("Empty point list")

    pts = np.array([[p["x"], p["y"]] for p in points])
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid

    _, _, vh = np.linalg.svd(centered)
    direction = vh[0]

    projections = centered @ direction
    min_proj, max_proj = projections.min(), projections.max()

    pt1 = centroid + min_proj * direction
    pt2 = centroid + max_proj * direction

    return [(float(pt1[0]), float(pt1[1])), (float(pt2[0]), float(pt2[1]))]


def draw_yolo_pose_label(image_path, label_path, kpt_shape=(32, 3), radius=5):
    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    with open(label_path, "r") as f:
        parts = f.readline().strip().split()

    x_center, y_center, bw, bh = map(float, parts[1:5])
    box = [
        int((x_center - bw / 2) * w),
        int((y_center - bh / 2) * h),
        int((x_center + bw / 2) * w),
        int((y_center + bh / 2) * h),
    ]
    cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), 1)

    kpts = parts[5:]
    for i in range(kpt_shape[0]):
        x = float(kpts[i * 3]) * w
        y = float(kpts[i * 3 + 1]) * h
        v = int(kpts[i * 3 + 2])

        if v == 0:
            continue
        color = (0, 255, 255) if v == 1 else (0, 0, 255)
        cv2.circle(image, (int(x), int(y)), radius, color, -1)
        cv2.putText(image, str(i), (int(x) + 5, int(y) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    cv2.imwrite("output3.jpg", image)
    return image


def draw_annotation(json_data, image_path, output_path):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    margin = 100
    img_canvas = np.zeros((h + 2 * margin, w + 2 * margin, 3), dtype=np.uint8)
    cv2.rectangle(img_canvas, (margin, margin), (w + margin, h + margin), (20, 20, 20), -1)

    for key, points in json_data.items():
        pts = []
        # if "circle" not in key.lower():
        #     continue
        points = get_convex_hull([(pt["x"], pt["y"]) for pt in points])
        for idx, pt in enumerate(points):
            x = int(pt[0] * w) + margin
            y = int(pt[1] * h) + margin
            pts.append((x, y))
            color = (255, 0, 0) if idx == 0 else (0, 255, 0)
            cv2.circle(img_canvas, (x, y), 2, color, -1)

        for i in range(len(pts) - 1):
            cv2.line(img_canvas, pts[i], pts[i + 1], (255, 0, 0), 1)

        if pts and "Middle line" in key:
            cv2.putText(img_canvas, key, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imwrite(output_path, img_canvas)
    print(f"Saved annotated image to {output_path}")


def draw_number_pos(numbers_pos, json_data, image_path, output_path):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    margin = 100
    img_canvas = np.zeros((h + 2 * margin, w + 2 * margin, 3), dtype=np.uint8)
    cv2.rectangle(img_canvas, (margin, margin), (w + margin, h + margin), (20, 20, 20), -1)

    for points in json_data.values():
        pts = []
        for idx, pt in enumerate(points):
            x = int(pt["x"] * w) + margin
            y = int(pt["y"] * h) + margin
            pts.append((x, y))
            color = (255, 0, 0) if idx == 0 else (0, 255, 0)
            cv2.circle(img_canvas, (x, y), 2, color, -1)

        for i in range(len(pts) - 1):
            cv2.line(img_canvas, pts[i], pts[i + 1], (255, 0, 0), 1)

    for idx, pt in enumerate(numbers_pos):
        x = int(pt[0] * w) + margin
        y = int(pt[1] * h) + margin
        cv2.circle(img_canvas, (x, y), 2, (0, 255, 0), -1)
        cv2.putText(img_canvas, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imwrite(output_path, img_canvas)
    print(f"Saved annotated image to {output_path}")


# ------------------------ Geometry Utilities ------------------------

def is_circle_center(name): return "circle central" in name.lower()
def is_circle_line(name): return "circle" in name.lower()

def angle_from_center(p, center=(0.5, 0.5)):
    dx, dy = p[0] - center[0], p[1] - center[1]
    return math.atan2(dy, dx) * 180 / math.pi

def normalize_angle(angle): return angle % 360

def ensure_clockwise(p1, p2, center=(0.5, 0.5)):
    a1, a2 = normalize_angle(angle_from_center(p1, center)), normalize_angle(angle_from_center(p2, center))
    return (p2, p1) if (a2 - a1 + 360) % 360 > 180 else (p1, p2)

def point_to_line_distance(pt, a, b):
    """Compute shortest distance from pt to line segment ab."""
    pa = np.array([pt[0] - a[0], pt[1] - a[1]])
    ab = np.array([b[0] - a[0], b[1] - a[1]])
    ab_len2 = ab.dot(ab)
    if ab_len2 == 0:
        return np.linalg.norm(pa)
    t = np.clip(pa.dot(ab) / ab_len2, 0, 1)
    proj = np.array([a[0], a[1]]) + t * ab
    return np.linalg.norm(np.array(pt) - proj)

def point_distance(p1, p2): return np.linalg.norm(np.array(p1) - np.array(p2))

def split_segment(start, end, num_points):
    if num_points < 2:
        raise ValueError("Need at least 2 points")
    return [(start[0] + (end[0] - start[0]) * i / (num_points - 1),
             start[1] + (end[1] - start[1]) * i / (num_points - 1))
            for i in range(num_points)]

def divide_points(pts, div_count=20):
    if len(pts) < 2:
        return []
    result = []
    for i in range(1, len(pts)):
        segment = split_segment(pts[i - 1], pts[i], div_count)
        result.extend(segment if i == 1 else segment[1:])
    return result

def side_of_line(pt, a, b):
    return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])


# ------------------------ File Utilities ------------------------

def get_all_files_in_dir(dir_path, extension):
    return [file[:-len(extension)] for root, _, files in os.walk(dir_path) for file in files if file.endswith(extension)]


# ------------------------ Main Conversion Pipeline ------------------------
def allocate_numbers(json_data):
    center = (0.5, 0.5)
    segments = {}

    with open("data_generator/point_yaml.json") as f:
        point_yaml = json.load(f)
        prefix_dirs = point_yaml["prefix_dirs"]
        num_allocs = point_yaml["num_allocs"]
        circle_cors = point_yaml["circle_cors"]

    # --- Step 1: Collect all line segments ---
    for name, pts in json_data.items():
        if is_circle_line(name):
            cor_name = circle_cors.get(name)
            if not cor_name or cor_name not in json_data:
                continue

            cor_pts_raw = json_data[cor_name]
            if len(cor_pts_raw) < 2:
                continue

            cor_pts = get_segment_covering_all_points(cor_pts_raw)

            t_pts = [(pt["x"], pt["y"]) for pt in pts]
            t_pts = get_convex_hull(t_pts)
            if is_circle_center(name):
                t_pts.append(t_pts[0])
            # print(t_pts)
            div_pts = divide_points(t_pts)
            circle_pts = []
            
            for pt in div_pts:
                if point_to_line_distance(pt, *cor_pts) < 0.02:
                    replaced = False

                    for i, cpt in enumerate(circle_pts):
                        if point_distance(pt, cpt) < 0.1:
                            # Check if pt is closer to cor_pts than cpt
                            if point_to_line_distance(pt, *cor_pts) < point_to_line_distance(cpt, *cor_pts):
                                circle_pts[i] = pt  # Replace
                            replaced = True
                            break

                    if not replaced:
                        circle_pts.append(pt)
            

            if len(circle_pts) == 1:
                ref_pt = circle_pts[0]
                circle_pts.append(max(div_pts, key=lambda pt: point_distance(ref_pt, pt)))

            if len(circle_pts) < 2:
                continue

            segments[name] = [circle_pts[0], circle_pts[-1]]
            continue

        if len(pts) < 2:
            continue

        segments[name] = get_segment_covering_all_points(pts)

    # --- Step 2: Find "Circle middle" using nearby lines or side detection ---
    for name, pts in json_data.items():
        if not is_circle_center(name):
            continue
        if len(pts) < 2:
            continue

        div_pts = divide_points([(pt["x"], pt["y"]) for pt in pts])
        mid_line_refs = ["Big rect. left main", "Big rect. right main"]

        def extract_line(cor_pts):
            return get_segment_covering_all_points(cor_pts)

        if all(ref in json_data for ref in mid_line_refs):
            cor_lines = [extract_line(json_data[ref]) for ref in mid_line_refs]
            segments["Circle middle"] = [
                min(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_lines[0])),
                min(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_lines[1]))
            ]

        elif mid_line_refs[0] in json_data:
            cor_pts = extract_line(json_data[mid_line_refs[0]])
            segments["Circle middle"] = [
                min(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_pts)),
                max(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_pts)),
            ]

        elif mid_line_refs[1] in json_data:
            try:
                cor_pts = extract_line(json_data[mid_line_refs[1]])
                segments["Circle middle"] = [
                    max(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_pts)),
                    min(div_pts, key=lambda pt: point_to_line_distance(pt, *cor_pts)),
                ]
            except Exception as e:
                print(len(cor_pts), len(div_pts))

        elif "Circle central" in segments:
            center_line = segments["Circle central"]
            left_pts, right_pts = [], []

            for pt in div_pts:
                side = side_of_line(pt, center_line[0], center_line[1])
                (left_pts if side > 0 else right_pts if side < 0 else []).append(pt)

            if left_pts and right_pts:
                segments["Circle middle"] = [
                    max(left_pts, key=lambda pt: point_to_line_distance(pt, *center_line)),
                    max(right_pts, key=lambda pt: point_to_line_distance(pt, *center_line)),
                ]

    # --- Step 3: Adjust direction of segments based on config ---
    def point_arrange(segments, new_segments, prefix, dirs):
        for name, pts in segments.items():
            if prefix not in name:
                continue

            dists = [[float("inf")] * 2 for _ in range(2)]
            targets = dirs[name]

            for i in range(2):
                for j in range(2):
                    target_name = targets[j]
                    if target_name in segments:
                        dists[i][j] = point_to_line_distance(
                            pts[i],
                            segments[target_name][0],
                            segments[target_name][1]
                        )

            for i in range(2):
                if (dists[i][1] < 0.01 and i == 0) or (dists[i][0] < 0.01 and i == 1):
                    new_segments[name] = [pts[1], pts[0]]
                    break
                elif (dists[i][1] < 0.01 and i == 1) or (dists[i][0] < 0.01 and i == 0):
                    new_segments[name] = [pts[0], pts[1]]
                    break
                elif "circle" in prefix.lower() and name not in new_segments:
                    if (dists[0][i] < dists[1][i] and i == 0) or (dists[1][i] < dists[0][i] and i == 1):
                        new_segments[name] = [pts[0], pts[1]]
                        break
                    elif (dists[0][i] < dists[1][i] and i == 1) or (dists[1][i] < dists[0][i] and i == 0):
                        new_segments[name] = [pts[1], pts[0]]
                        break

        return new_segments

    new_segments = {}
    for prefix, dirs in prefix_dirs.values():
        new_segments = point_arrange(segments, new_segments, prefix, dirs)

    # --- Step 4: Fix "Circle middle" direction relative to "Circle central" ---
    if "Circle middle" in segments and "Circle middle" not in new_segments:
        new_segments["Circle middle"] = segments["Circle middle"]
    if "Circle middle" in new_segments and "Circle central" in new_segments:
        center_line = segments["Circle central"]
        middle_line = segments["Circle middle"]

        if side_of_line(middle_line[0], *center_line) < 0 and side_of_line(middle_line[1], *center_line) > 0:
            new_segments["Circle middle"] = [middle_line[1], middle_line[0]]
        else:
            new_segments["Circle middle"] = [middle_line[0], middle_line[1]]

    # --- Step 5: Assign final number positions ---
    numbers_pos = [(-1, -1) for _ in range(33)]
    for name, pts in new_segments.items():
        for i in range(2):
            num = num_allocs[name][i]
            pt = pts[i]

            if 0.02 <= pt[0] <= 0.98 and 0.02 <= pt[1] <= 0.98:
                if numbers_pos[num][0] == -1:
                    numbers_pos[num] = pt

    return numbers_pos[1:]


def save_dec_data(source_folder, dest_folder, img_id = "00000"):
    os.makedirs(f"{dest_folder}/images", exist_ok=True)
    os.makedirs(f"{dest_folder}/labels", exist_ok=True)

    img_ids = get_all_files_in_dir(source_folder, ".jpg")

    for img_id in tqdm(img_ids):
        with open(f"{source_folder}/{img_id}.json") as f:
            data = json.load(f)

        numbers_pos = allocate_numbers(data)

        keypoints = []
        for x, y in numbers_pos:
            keypoints.extend([0.0, 0.0, 0] if x == -1 or y == -1 else [round(x, 6), round(y, 6), 2])

        label = f"0 0.5 0.5 1 1 " + " ".join(map(str, keypoints))
        nw_img_id = img_id
        if "2023" in source_folder:
            nw_img_id = "2023" + img_id
        with open(f"{dest_folder}/labels/{nw_img_id}.txt", "w") as f:
            f.write(label)

        cv2.imwrite(f"{dest_folder}/images/{nw_img_id}.jpg", cv2.imread(f"{source_folder}/{img_id}.jpg"))


def main():
    save_dec_data("calibration-2023/valid", "calib_dataset/valid")
    save_dec_data("calibration-2023/test", "calib_dataset/test")
    save_dec_data("calibration/valid", "calib_dataset/valid")
    save_dec_data("calibration/test", "calib_dataset/test")
    save_dec_data("calibration/train", "calib_dataset/train")
    save_dec_data("calibration-2023/train", "calib_dataset/train")
    # import time

    # for i in range(1000, 1200):
    #     with open(f"calibration-2023/train/0{i}.json") as f:
    #         d = json.load(f)
    #         draw_annotation(d, f"calibration-2023/train/0{i}.jpg", "output2.jpg")

    #     draw_yolo_pose_label(
    #             f"calib_dataset/train/images/20230{i}.jpg",
    #             f"calib_dataset/train/labels/20230{i}.txt"
    #         )
    #     time.sleep(5)


if __name__ == "__main__":
    main()
