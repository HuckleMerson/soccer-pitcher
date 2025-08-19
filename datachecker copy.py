import os
import json
import cv2
import numpy as np
from tqdm import tqdm

import cv2
import os


def draw_yolo_pose_label(image_path, label_path, kpt_shape=(32, 3), radius=5):
    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    # Load YOLO label
    with open(label_path, "r") as f:
        line = f.readline().strip()
    parts = line.split()

    # Parse bounding box (optional)
    x_center, y_center, bw, bh = map(float, parts[1:5])
    box = [
        int((x_center - bw / 2) * w),
        int((y_center - bh / 2) * h),
        int((x_center + bw / 2) * w),
        int((y_center + bh / 2) * h),
    ]
    cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), 1)

    # Parse keypoints
    kpts = parts[5:]
    for i in range(kpt_shape[0]):
        x = float(kpts[i * 3]) * w
        y = float(kpts[i * 3 + 1]) * h
        v = int(kpts[i * 3 + 2])

        if v == 0:
            continue  # not labeled
        elif v == 1:
            color = (0, 255, 255)  # yellow for invisible
        else:
            color = (0, 0, 255)  # green for visible

        cv2.circle(image, (int(x), int(y)), radius, color, -1)
        cv2.putText(
            image,
            str(i),
            (int(x) + 5, int(y) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    cv2.imwrite("output3.jpg", image)
    return image


def draw_annotation(json_data, image_path, output_path):
    # Load image
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    # Define color and thickness
    point_color = (0, 255, 0)  # green
    line_color = (255, 0, 0)  # red
    radius = 2
    thickness = 1

    margin = 100
    img = np.zeros((h + margin * 2, w + margin * 2, 3), dtype=np.uint8)

    cv2.rectangle(img, (margin, margin), (w + margin, h + margin), (20, 20, 20), -1)

    for key, points in json_data.items():
        pts = []

        for idx, pt in enumerate(points):
            x = int(pt[0] * w) + margin
            y = int(pt[1] * h) + margin
            pts.append((x, y))
            if idx == 0:
                point_color = (255, 0, 0)
            else:
                point_color = (0, 255, 0, 100)
            cv2.circle(img, (x, y), radius, point_color, -1)

        # Optionally draw lines between points
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], line_color, thickness)

        # Optionally label the group
        if pts and "Middle line" in key:
            cv2.putText(
                img,
                key,
                (pts[0][0], pts[0][1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

    # Save result
    cv2.imwrite(output_path, img)
    print(f"Saved annotated image to {output_path}")


def draw_number_pos(numbers_pos, json_data, image_path, output_path):
    # Load image
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    # Define color and thickness
    point_color = (0, 255, 0)  # green
    line_color = (255, 0, 0)  # red
    radius = 2
    thickness = 1

    margin = 100
    img = np.zeros((h + margin * 2, w + margin * 2, 3), dtype=np.uint8)

    cv2.rectangle(img, (margin, margin), (w + margin, h + margin), (20, 20, 20), -1)

    for key, points in json_data.items():
        pts = []

        for idx, pt in enumerate(points):
            x = int(pt["x"] * w) + margin
            y = int(pt["y"] * h) + margin
            pts.append((x, y))
            if idx == 0:
                point_color = (255, 0, 0)
            else:
                point_color = (0, 255, 0, 100)
            cv2.circle(img, (x, y), radius, point_color, -1)

        # Optionally draw lines between points
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], line_color, thickness)

        # Optionally label the group
        # if pts and "Middle line" in key:
        #     cv2.putText(img, key, (pts[0][0], pts[0][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    for idx, pt in enumerate(numbers_pos):
        x = int(pt[0] * w) + margin
        y = int(pt[1] * h) + margin
        cv2.circle(img, (x, y), radius, point_color, -1)

        # Optionally draw lines between points
        cv2.putText(
            img, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )

    # Save result
    cv2.imwrite(output_path, img)
    print(f"Saved annotated image to {output_path}")


def get_all_files_in_dir(dir_path, extension):
    result = []
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            if file.endswith(extension):
                result.append(file[: -len(extension)])
    return result


import math

import json
import math


def is_circle_center(name):
    return "circle central" in name.lower()


def is_circle_line(name):
    return "circle" in name.lower()


def angle_from_center(p, center=(0.5, 0.5)):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    return math.atan2(dy, dx) * 180 / math.pi  # degrees


def normalize_angle(angle):
    return angle % 360


def ensure_clockwise(p1, p2, center=(0.5, 0.5)):
    angle1 = normalize_angle(angle_from_center(p1, center))
    angle2 = normalize_angle(angle_from_center(p2, center))
    delta = (angle2 - angle1 + 360) % 360
    if delta > 180:
        return p2, p1  # flip
    return p1, p2  # already clockwise


def point_to_line_distance(pt, line_start, line_end):
    """
    Computes the shortest distance from a point to a line segment.

    Parameters:
        pt         -- (x, y) point
        line_start -- (x1, y1) start of line segment
        line_end   -- (x2, y2) end of line segment

    Returns:
        distance (float)
    """
    px, py = pt
    x1, y1 = line_start
    x2, y2 = line_end

    line_vec = np.array([x2 - x1, y2 - y1])
    pt_vec = np.array([px - x1, py - y1])

    line_len_sq = line_vec.dot(line_vec)
    if line_len_sq == 0:
        # A and B are the same point
        return np.linalg.norm(pt_vec)

    # Projection scalar (clamped to [0,1] for segment)
    t = np.clip(pt_vec.dot(line_vec) / line_len_sq, 0, 1)

    # Closest point on segment
    proj = np.array([x1, y1]) + t * line_vec

    # Distance from point to closest point
    return np.linalg.norm(np.array([px, py]) - proj)


def point_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def split_segment(start, end, num_points):
    """
    Splits a line segment into num_points evenly spaced points (including start and end).
    """
    if num_points < 2:
        raise ValueError("num_points must be at least 2 (start and end)")

    x1, y1 = start
    x2, y2 = end

    return [
        (x1 + (x2 - x1) * i / (num_points - 1), y1 + (y2 - y1) * i / (num_points - 1))
        for i in range(num_points)
    ]


def divide_points(pts, div_count=7):
    """
    Divides a polyline defined by `pts` into evenly spaced points along each segment.
    Avoids duplicating points at segment joins.
    """
    if len(pts) < 2:
        return []

    div_pts = []
    for i in range(1, len(pts)):
        segment_pts = split_segment(pts[i - 1], pts[i], div_count)
        # Keep all for the first segment; skip the first point for others
        if i == 1:
            div_pts.extend(segment_pts)
        else:
            div_pts.extend(segment_pts[1:])
    return div_pts


def side_of_line(pt, line_start, line_end):
    # Cross product sign determines which side of the line
    return (line_end[0] - line_start[0]) * (pt[1] - line_start[1]) - (
        line_end[1] - line_start[1]
    ) * (pt[0] - line_start[0])


def allocate_numbers(json_data):
    center = (0.5, 0.5)
    segments = {}

    with open("data_generator/point_yaml.json") as f:
        point_yaml = json.load(f)
        prefix_dirs = point_yaml["prefix_dirs"]
        num_allocs = point_yaml["num_allocs"]
        circle_cors = point_yaml["circle_cors"]

    for name, pts in json_data.items():

        if is_circle_line(name):  # check if it is circle
            cor_name = circle_cors[name]
            if cor_name not in json_data:
                continue
            cor_pts = json_data[cor_name]
            if len(cor_pts) < 2:
                continue
            cor_pts = [
                (cor_pts[0]["x"], cor_pts[0]["y"]),
                (cor_pts[-1]["x"], cor_pts[-1]["y"]),
            ]
            circle_pts = []
            t_pts = [(pt["x"], pt["y"]) for pt in pts]
            div_pts = divide_points(t_pts)

            for pt in div_pts:
                if point_to_line_distance(pt, cor_pts[0], cor_pts[1]) < 0.01:
                    if (
                        len(circle_pts) > 1
                        and min([point_distance(pt, cpt) for cpt in circle_pts]) < 0.05
                    ):
                        continue
                    circle_pts.append(pt)

            if len(circle_pts) == 1:
                # Find the point in div_pts farthest from the single point in circle_pts
                ref_pt = circle_pts[0]
                mx_dist_pt = max(div_pts, key=lambda pt: point_distance(ref_pt, pt))
                circle_pts.append(mx_dist_pt)

            if len(circle_pts) < 2:
                continue

            circle_pts = [circle_pts[0], circle_pts[-1]]
            if point_distance(circle_pts[0], circle_pts[1]) < 0.1:
                continue
            segments[name] = circle_pts
            continue  # skip arcs or circles

        if len(pts) < 2:
            continue
        # p1c, p2c = ensure_clockwise((pts[0]["x"], pts[0]["y"]), (pts[-1]["x"], pts[-1]["y"]), center)
        # segments[name] = [p1c, p2c]
        segments[name] = [(pts[0]["x"], pts[0]["y"]), (pts[-1]["x"], pts[-1]["y"])]

    for name, pts in json_data.items():
        if is_circle_center(name):
            for_middle_lines = ["Big rect. left main", "Big rect. right main"]

            t_pts = [(pt["x"], pt["y"]) for pt in pts]
            div_pts = divide_points(t_pts)

            if for_middle_lines[0] in json_data and for_middle_lines[1] in json_data:
                cor_names = for_middle_lines
                cor_pts_list = [json_data[cor_name] for cor_name in cor_names]

                if len(cor_pts_list[0]) >= 2 and len(cor_pts_list[1]) >= 2:
                    cor_lines = [
                        [
                            (cor_pts[0]["x"], cor_pts[0]["y"]),
                            (cor_pts[-1]["x"], cor_pts[-1]["y"]),
                        ]
                        for cor_pts in cor_pts_list
                    ]

                    segments["Circle middle"] = [
                        min(
                            div_pts,
                            key=lambda pt: point_to_line_distance(pt, *cor_lines[0]),
                        ),
                        min(
                            div_pts,
                            key=lambda pt: point_to_line_distance(pt, *cor_lines[1]),
                        ),
                    ]

            elif for_middle_lines[0] in json_data:
                cor_name = for_middle_lines[0]
                cor_pts = json_data[cor_name]
                if len(cor_pts) < 2:
                    continue
                cor_pts = [
                    (cor_pts[0]["x"], cor_pts[0]["y"]),
                    (cor_pts[-1]["x"], cor_pts[-1]["y"]),
                ]

                segments["Circle middle"] = [
                    min(
                        div_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, cor_pts[0], cor_pts[1]
                        ),
                    ),
                    max(
                        div_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, cor_pts[0], cor_pts[1]
                        ),
                    ),
                ]

            elif for_middle_lines[1] in json_data:
                cor_name = for_middle_lines[1]
                cor_pts = json_data[cor_name]
                if len(cor_pts) < 2:
                    continue
                cor_pts = [
                    (cor_pts[0]["x"], cor_pts[0]["y"]),
                    (cor_pts[-1]["x"], cor_pts[-1]["y"]),
                ]

                segments["Circle middle"] = [
                    max(
                        div_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, cor_pts[0], cor_pts[1]
                        ),
                    ),
                    min(
                        div_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, cor_pts[0], cor_pts[1]
                        ),
                    ),
                ]
            else:
                center_line = segments["Circle center"]
                left_pts = []
                right_pts = []

                for pt in div_pts:
                    side = side_of_line(pt, center_line[0], center_line[1])
                    if side > 0:
                        left_pts.append(pt)
                    elif side < 0:
                        right_pts.append(pt)

                if left_pts and right_pts:
                    left_pt = max(
                        left_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, center_line[0], center_line[1]
                        ),
                    )
                    right_pt = max(
                        right_pts,
                        key=lambda pt: point_to_line_distance(
                            pt, center_line[0], center_line[1]
                        ),
                    )
                    segments["Circle middle"] = [left_pt, right_pt]

    def point_arrange(segments, new_segments, prefix, dirs):
        for name, pts in segments.items():
            if prefix in name:
                dists = [[float("inf")] * 2 for _ in range(2)]
                target_directions = dirs[name]
                for i in range(2):
                    for j in range(2):
                        if target_directions[j] in segments:
                            dists[i][j] = point_to_line_distance(
                                pts[i],
                                segments[target_directions[j]][0],
                                segments[target_directions[j]][1],
                            )
                # print(dists, name)
                for i in range(2):
                    if dists[i][1] < 0.01 and i == 0 or dists[i][0] < 0.01 and i == 1:
                        new_segments[name] = [pts[1], pts[0]]
                        break
                    elif dists[i][1] < 0.01 and i == 1 or dists[i][0] < 0.01 and i == 0:
                        new_segments[name] = [pts[0], pts[1]]
                        break
                    elif "circle" in prefix.lower() and name not in new_segments:
                        # print(prefix, dists)
                        if (
                            dists[0][i] < dists[1][i]
                            and i == 0
                            or dists[1][i] < dists[0][i]
                            and i == 1
                        ):
                            new_segments[name] = [pts[0], pts[1]]
                            break
                        elif (
                            dists[0][i] < dists[1][i]
                            and i == 1
                            or dists[1][i] < dists[0][i]
                            and i == 0
                        ):
                            new_segments[name] = [pts[1], pts[0]]
                            break
        return new_segments

    new_segments = {}
    for _, val in prefix_dirs.items():
        prefix, dirs = val[0], val[1]
        new_segments = point_arrange(segments, new_segments, prefix, dirs)

    if "Circle middle" in new_segments and "Circle central" in new_segments:
    
        center_line = segments["Circle central"]
        middle_line = segments["Circle middle"]
        # print(side_of_line(middle_line[0], center_line[0], center_line[1]))
        # print(side_of_line(middle_line[1], center_line[0], center_line[1]))
        if side_of_line(middle_line[0], center_line[0], center_line[1]) < 0 and side_of_line(middle_line[1], center_line[0], center_line[1]) > 0:
            new_segments["Circle middle"] = [middle_line[1], middle_line[0]]

    numbers_pos = [(-1, -1) for _ in range(33)]
    for name, pts in new_segments.items():
        for i in range(2):
            num = num_allocs[name][i]
            pt = pts[i]
            print(name, num, pt)
            if pt[0] < 0.02 or pt[1] < 0.02 or pt[0] > 0.98 or pt[1] > 0.98:
                continue
            if numbers_pos[num][0] == -1:
                numbers_pos[num] = pt

    return numbers_pos[1:]


def save_dec_data(source_folder, dest_folder):
    all_imgs_ids = get_all_files_in_dir(source_folder, ".jpg")
    all_imgs_ids = ["00225"]

    for img_id in tqdm(all_imgs_ids):
        with open(f"{source_folder}/{img_id}.json") as f:
            data = json.load(f)
            f.close()
        os.makedirs(f"{dest_folder}/images", exist_ok=True)
        os.makedirs(f"{dest_folder}/labels", exist_ok=True)
        numbers_pos = allocate_numbers(data)

        keypoints_flat = []
        for kp in numbers_pos:
            x, y = kp[:2]

            if x == -1 or y == -1:
                keypoints_flat.extend([0.0, 0.0, 0])
            else:
                keypoints_flat.extend([round(x, 6), round(y, 6), 2])

        line = f"0 0.5 0.5 1 1 " + " ".join(map(str, keypoints_flat))

        with open(f"{dest_folder}/labels/{img_id}.txt", "w") as f:
            f.write(line)
            f.close()

        cv2.imwrite(
            f"{dest_folder}/images/{img_id}.jpg",
            cv2.imread(f"{source_folder}/{img_id}.jpg"),
        )


def main():
    save_dec_data("calibration/train", "calib_dataset/train")
    save_dec_data("calibration/valid", "calib_dataset/valid")
    save_dec_data("calibration/test", "calib_dataset/test")


if __name__ == "__main__":
    main()
    draw_yolo_pose_label(
        "calib_dataset/train/images/00225.jpg", "calib_dataset/train/labels/00225.txt"
    )


"""

        # if mx < len(data):
        #     mx = len(data)
        #     print(img_id)
        
        # for key, val in data.items():
        #     if key not in line_tags:
        #         line_tags[key] = len(val)
        #     elif len(val) != line_tags[key] and "circle central" in key.lower():
        #         # continue
        #         print(f"Key {key} / {img_id} /  has different number of points: {len(val)} != {line_tags[key]}")
        #         # return
        
        # draw_annotation(data, f"calibration/train/{img_id}.jpg", f"calibration/train/{img_id}.jpg")

    # with open("line_tags.json", "w") as f:
    #     json.dump(line_tags, f, indent = 4)
    # # print(line_tags)
    # for i in range(45, 100):
    #     json_file_name = f"calibration/train/000{i}.json"
    #     img_file_name = json_file_name[:-len(".json")] + ".jpg"

    #     with open(json_file_name) as f:
    #         data = json.load(f)

    #     numbers_pos = allocate_numbers(data)

    #     # draw_annotation(dec_data, "calibration/train/10417.jpg", "output.jpg")
    #     draw_number_pos(numbers_pos, data, img_file_name, "output.jpg")
    #     cv2.imwrite("output_img.jpg", cv2.imread(img_file_name))
    #     print(i)
    #     import time
    #     time.sleep(3)
"""
