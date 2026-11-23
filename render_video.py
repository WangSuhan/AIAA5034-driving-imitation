"""Render measured MetaDrive trajectories as an annotated, smooth top-down replay."""
import argparse
import bisect
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
INK, MUTED, BG = "#152b3b", "#637887", "#ecf1f3"
COLORS = {"ppo": "#7656c9", "bc": "#168bd2", "dagger": "#119778"}
FONTS = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(BOLD if bold else FONT, size)
    return FONTS[key]


def text(draw, xy, value, size=28, fill=INK, bold=False):
    draw.text(xy, value, font=font(size, bold), fill=fill)


def world_transform(center, scale, box):
    left, top, right, bottom = box
    cx, cy = (left + right) / 2, (top + bottom) / 2
    def project(point):
        # Forward travel is upward, so the map is visibly a Y.
        return (cx - (point[1] - center[1]) * scale, cy - (point[0] - center[0]) * scale)
    return project


def dashed(draw, points, fill, width=2, period=16, dash=8):
    travelled = 0.
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        length = np.linalg.norm(b - a)
        count = max(1, int(length / 2))
        for i in range(count):
            t0, t1 = i / count, (i + 1) / count
            if (travelled + t0 * length) % period < dash:
                p, q = a + (b - a) * t0, a + (b - a) * t1
                draw.line([tuple(p), tuple(q)], fill=fill, width=width)
        travelled += length


def draw_roads(draw, geometry, project, branch, zoom=False):
    for lane in geometry:
        color = "#344859" if lane["branch"] in (None, branch) else "#53636c"
        draw.polygon([project(p) for p in lane["polygon"]], fill=color)
    for lane in geometry:
        draw.line([project(p) for p in lane["left"]], fill="#d7e0e4", width=2)
        draw.line([project(p) for p in lane["right"]], fill="#d7e0e4", width=2)
        if lane["branch"] in (None, branch):
            dashed(draw, [project(p) for p in lane["center"]], "#b4c8ef", 2 if zoom else 2,
                   period=28 if zoom else 22, dash=12 if zoom else 9)


def car(draw, project, state, scale, color):
    center = np.array([state["x"], state["y"]])
    forward = np.array([math.cos(state["yaw"]), math.sin(state["yaw"])])
    side = np.array([-forward[1], forward[0]])
    def rectangle(along0, along1, width):
        return [project(center + forward * a + side * b)
                for a, b in [(along0, -width), (along1, -width), (along1, width), (along0, width)]]
    # Geometry is a display glyph; position and heading come directly from the simulator.
    draw.polygon(rectangle(-2.2, 2.2, .95), fill=color, outline="white", width=max(1, int(scale / 6)))
    draw.polygon(rectangle(.35, 1.3, .72), fill="#172c3d")
    draw.polygon(rectangle(-1.5, -.8, .72), fill="#badce5")
    nose = center + forward * 2.2
    draw.line([project(nose - side * .65), project(nose + side * .65)], fill="white", width=2)


def interpolate(frames, t):
    times = [f["time"] for f in frames]
    index = max(0, min(len(frames) - 2, bisect.bisect_right(times, t) - 1))
    a, b = frames[index], frames[index + 1]
    alpha = float(np.clip((t - a["time"]) / .1, 0, 1))
    state = {k: a[k] + (b[k] - a[k]) * alpha for k in ("x", "y", "yaw", "steer", "lateral_m", "heading_rad", "speed_mps")}
    state["time"] = t
    return state


def phase_at(case, state):
    point = np.array([state["x"], state["y"]])
    lanes = [g for g in case["geometry"] if g["branch"] in (None, case["scenario"]["branch"])]
    closest = min(lanes, key=lambda g: np.linalg.norm(np.array(g["center"]) - point, axis=1).min())
    return {"approach": "入口直道", "fork_curve": "Y 形分叉弯道", "exit_straight": "出口直道"}[closest["phase"]]


def make_frame(case, chapter, movie_t, intro, active_duration, speed):
    duration = case["frames"][-1]["time"]
    simulation_t = float(np.clip((movie_t - intro) * speed, 0, duration))
    state = interpolate(case["frames"], simulation_t)
    final = movie_t >= intro + active_duration
    success = case["result"]["success"]
    color = COLORS[case["algorithm"]]
    status_color = "#108f68" if success else "#d84b50"
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 134), fill="white")
    draw.rectangle((0, 0, 14, 134), fill=color)
    text(draw, (42, 18), case["title"], 44, bold=True)
    text(draw, (44, 82), "MetaDrive Y 路口 · 真实策略轨迹重放", 23, MUTED)
    for i, label in enumerate(["PPO 成功", "BC 成功", "BC 失败", "DAgger 成功", "DAgger 失败"]):
        x = 1040 + i * 168
        draw.rounded_rectangle((x, 38, x + 156, 92), radius=10, fill=color if i == chapter - 1 else "#edf2f5")
        text(draw, (x + 12, 48), label, 19, "white" if i == chapter - 1 else MUTED, bold=i == chapter - 1)
    mainbox = (24, 154, 1090, 972)
    draw.rounded_rectangle(mainbox, radius=20, fill="#dfe9e2")
    points = np.concatenate([np.array(g["polygon"]) for g in case["geometry"]])
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    scale = min((mainbox[2] - mainbox[0] - 100) / (hi[1] - lo[1]),
                (mainbox[3] - mainbox[1] - 110) / (hi[0] - lo[0]))
    project = world_transform(center, scale, mainbox)
    draw_roads(draw, case["geometry"], project, case["scenario"]["branch"])
    history = [project([f["x"], f["y"]]) for f in case["frames"] if f["time"] <= simulation_t]
    history.append(project([state["x"], state["y"]]))
    if len(history) > 1:
        draw.line(history, fill=color, width=4)
    car(draw, project, state, scale, status_color if final else color)
    text(draw, (48, 169), "全局路口", 25, bold=True)
    text(draw, (49, 207), "虚线：目标路线     彩线：实际轨迹", 20, MUTED)
    goal_lane = next(g for g in case["geometry"] if g["branch"] == case["scenario"]["branch"] and g["phase"] == "exit_straight")
    goal = project(goal_lane["center"][-1])
    draw.ellipse((goal[0] - 11, goal[1] - 11, goal[0] + 11, goal[1] + 11), fill="#108f68", outline="white", width=2)
    text(draw, (goal[0] + 18, goal[1] - 15), "目标出口", 22, "#096c52", bold=True)
    fork = project([50., 0.])
    draw.ellipse((fork[0] - 9, fork[1] - 9, fork[0] + 9, fork[1] + 9), outline="#f2b544", width=3)
    text(draw, (fork[0] - 114, fork[1] + 12), "分叉点", 21, "#82611c")

    # A separate clipped canvas prevents zoomed roads from covering captions.
    zoom = Image.new("RGB", (788, 420), "#dfe9e2")
    zd = ImageDraw.Draw(zoom)
    zp = world_transform([state["x"] + 6., state["y"]], 13., (0, 0, 788, 420))
    draw_roads(zd, case["geometry"], zp, case["scenario"]["branch"], zoom=True)
    car(zd, zp, state, 13., status_color if final else color)
    image.paste(zoom, (1110, 188))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1110, 150, 1898, 192), radius=8, fill="white")
    text(draw, (1130, 153), "车辆跟随放大", 23, bold=True)
    text(draw, (1570, 153), f"{speed:g}×播放" + ("（慢放）" if speed < 1 else ""), 22, MUTED)

    draw.rounded_rectangle((1110, 628, 1898, 972), radius=16, fill="white")
    text(draw, (1132, 645), "实时状态", 27, bold=True)
    text(draw, (1514, 651), phase_at(case, state), 23, color, bold=True)
    text(draw, (1135, 699), f"仿真时间   {simulation_t:5.2f} s", 27)
    text(draw, (1510, 699), f"车速   {state['speed_mps']:.1f} m/s", 27)
    lat_color = "#d84b50" if abs(state["lateral_m"]) > 1.6 else INK
    text(draw, (1135, 747), f"横向误差   {state['lateral_m']:+.2f} m", 29, lat_color, bold=True)
    text(draw, (1510, 751), "失败阈值：±1.6 m", 23, MUTED)
    # Signed lateral-error gauge. The physical value is never clipped in the numeric readout.
    gx, gy, gw = 1145, 820, 715
    draw.rounded_rectangle((gx, gy, gx + gw, gy + 18), radius=8, fill="#e2ebee")
    draw.rectangle((gx + .1 * gw, gy, gx + .9 * gw, gy + 18), fill="#c5e5d6")
    for value in (-1.6, 0., 1.6):
        xx = gx + ((value + 2.) / 4.) * gw
        draw.line((xx, gy - 6, xx, gy + 26), fill=MUTED, width=2)
    indicator = gx + np.clip((state["lateral_m"] + 2.) / 4., 0, 1) * gw
    draw.ellipse((indicator - 9, gy - 5, indicator + 9, gy + 23), fill=color if abs(state["lateral_m"]) <= 1.6 else "#d84b50")
    s = case["scenario"]
    text(draw, (1135, 867), f"起始偏移 {s['offset']:+.1f} m  ·  航向偏差 {math.degrees(s['heading']):+.1f}°", 23, MUTED)
    text(draw, (1135, 908), f"起点距分叉 {s['approach_distance']:g} m  ·  地图 {s['map_seed']}  ·  目标右支", 23, MUTED)

    if case["stress_test"]:
        banner, bcolor = "额外压力测试：原始基线中 DAgger 无失败；本段使用更近起点和更大航向偏差。", "#98641a"
    elif case["algorithm"] in ("bc", "dagger"):
        banner, bcolor = "BC 成功/失败使用同一检查点；PPO 与 DAgger 成功段使用相同偏心条件。", MUTED
    else:
        banner, bcolor = "PPO 专家：训练 151,552 步；独立验证的路线成功率与偏心恢复率均为 100%。", MUTED
    text(draw, (40, 990), banner, 24, bcolor)
    text(draw, (40, 1032), "MetaDrive 物理仿真  |  10 Hz 策略控制，30 fps 插值重放  |  无背景交通  |  片段为实例，不代表失败率", 20, MUTED)

    if movie_t < intro:
        draw.rounded_rectangle((223, 420, 930, 605), radius=22, fill="#ffffff")
        text(draw, (252, 438), f"{chapter:02d} / 05   " + case["title"], 34, color, True)
        subtitle = "加强初始条件；0.25×慢放" if case["stress_test"] else "确定性策略 · 实际仿真轨迹"
        text(draw, (253, 509), subtitle, 29, MUTED)
    elif final:
        label = "成功：抵达指定出口" if success else "失败：分叉弯道横向误差超过 1.6 m"
        draw.rounded_rectangle((143, 424, 1001, 543), radius=20, fill="white", outline=status_color, width=3)
        text(draw, (170, 452), label, 35, status_color, True)
    # Episode progress is separate from simulation time during title and outcome holds.
    progress = np.clip(movie_t / (intro + active_duration + 2.), 0, 1)
    draw.rectangle((0, H - 6, W * progress, H), fill=color)
    return image


def encode_case(case, chapter, output):
    speed = .25 if case["stress_test"] else .5 if not case["result"]["success"] else 1.
    intro, hold = 2., 2.
    active = case["frames"][-1]["time"] / speed
    frames = int(round((intro + active + hold) * FPS))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
           "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i in range(frames):
            frame = make_frame(case, chapter, i / FPS, intro, active, speed)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {output}")
    return dict(path=str(output), duration=frames / FPS, simulation_seconds=case["frames"][-1]["time"],
                playback_speed=speed, frames=frames, fps=FPS, width=W, height=H)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/videos")
    args = p.parse_args()
    root = Path(args.run)
    manifest = json.loads((root / "manifest.json").read_text())
    (root / "clips").mkdir(exist_ok=True)
    rendered, thumbs = [], []
    for chapter, key in enumerate(manifest["order"], 1):
        case = json.loads((root / "cases" / f"{key}.json").read_text())
        record = encode_case(case, chapter, root / "clips" / f"{key}.mp4")
        record["title"] = case["title"]
        rendered.append(record)
        thumbs.append(make_frame(case, chapter, 2 + case['frames'][-1]['time'] / record['playback_speed'] + .5,
                                 2., case['frames'][-1]['time'] / record['playback_speed'], record['playback_speed']))
        print(f"ENCODED {key} duration={record['duration']:.2f}s", flush=True)
    concat = root / "concat.txt"
    concat.write_text("".join("file '" + str(Path(r["path"]).resolve()).replace("'", "'\\''") + "'\n" for r in rendered))
    metadata, elapsed = [";FFMETADATA1"], 0.
    for r in rendered:
        metadata.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(elapsed*1000)}",
                         f"END={round((elapsed+r['duration'])*1000)}", f"title={r['title']}"])
        elapsed += r["duration"]
    (root / "chapters.ffmetadata").write_text("\n".join(metadata) + "\n")
    movie = root / "ppo_bc_dagger_y_junction.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-i", str(root / "chapters.ffmetadata"), "-map_metadata", "1", "-map_chapters", "1",
                    "-c", "copy", "-movflags", "+faststart", str(movie)], check=True)
    contact = Image.new("RGB", (1920, 3 * 588), BG)
    for i, img in enumerate(thumbs):
        thumbnail = img.resize((960, 540), Image.Resampling.LANCZOS)
        contact.paste(thumbnail, ((i % 2) * 960, (i // 2) * 588))
    contact.save(root / "preview.png")
    (root / "video_metadata.json").write_text(json.dumps(dict(
        movie=str(movie), clips=rendered, total_duration=elapsed,
        rendering="True MetaDrive positions/headings; vector road polygons and vehicle glyphs; interpolation is display only",
        language="Chinese burned-in captions", audio=False), ensure_ascii=False, indent=2))
    print(f"VIDEO COMPLETE {movie} duration={elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
