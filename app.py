from flask import Flask, render_template, request, redirect, url_for, session
import cv2
import os
import numpy as np
import subprocess
import time

app = Flask(__name__)
app.secret_key = "deepedit_ai_secret"

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ---------------------------------
# Scene Classification
# ---------------------------------
def classify_scene(frame, prev_gray=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    brightness = gray.mean()
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    motion_score = 0
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = diff.mean()

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.sum(mask_green > 0) / mask_green.size

    if blur_score < 60:
        return "📉 Blurry Scene", gray, green_ratio, blur_score, motion_score, brightness

    if motion_score > 20:
        return "🏃 Fast Motion Scene", gray, green_ratio, blur_score, motion_score, brightness

    if brightness < 50:
        return "🌑 Dark Scene", gray, green_ratio, blur_score, motion_score, brightness

    if brightness < 90:
        return "🌙 Low Light Scene", gray, green_ratio, blur_score, motion_score, brightness

    if brightness > 180:
        return "☀️ Very Bright Scene", gray, green_ratio, blur_score, motion_score, brightness

    if green_ratio > 0.08 and brightness > 120:
        return "🌳 Outdoor Scene", gray, green_ratio, blur_score, motion_score, brightness

    return "🏠 Indoor Scene", gray, green_ratio, blur_score, motion_score, brightness


# ---------------------------------
# Generate Suggestions (Always 8)
# ---------------------------------
def generate_suggestions(avg_brightness, avg_blur, avg_motion, avg_green_ratio):
    suggestions = []

    # Blur based
    if avg_blur < 80:
        suggestions.append("Apply sharpening filter")
    else:
        suggestions.append("Apply cinematic sharpness")

    # Motion based
    if avg_motion > 18:
        suggestions.append("Apply warp stabilizer (reduce shake)")
        suggestions.append("Add slow motion effect")
    else:
        suggestions.append("Add smooth transitions")
        suggestions.append("Add slow motion effect")

    # Brightness based
    if avg_brightness < 60:
        suggestions.append("Increase exposure strongly")
    else:
        suggestions.append("Adjust brightness and contrast")

    # Outdoor/Indoor tone
    suggestions.append("Apply warm indoor color tone")

    # Always include
    suggestions.append("Add fade transitions")
    suggestions.append("Improve audio clarity")
    suggestions.append("Trim unnecessary scenes")

    # Remove duplicates and return first 8
    suggestions = list(dict.fromkeys(suggestions))
    return suggestions[:8]


# ---------------------------------
# Story Generator
# ---------------------------------
def generate_story(scenes):
    if not scenes:
        return "No scenes detected."

    story = f"The video starts with {scenes[0]}. "
    for i in range(1, len(scenes)):
        story += f"Then it transitions into {scenes[i]}. "
    story += "Overall, the video gives smooth storytelling."

    return story


# ---------------------------------
# Upload Page
# ---------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("video")

        if file and file.filename != "":
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            session["video_path"] = filepath

            cap = cv2.VideoCapture(filepath)

            scenes = []
            prev_gray = None

            brightness_list = []
            blur_list = []
            motion_list = []
            green_ratio_list = []

            count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # analyze every 10 frames
                if count % 10 == 0:
                    scene, gray, green_ratio, blur_score, motion_score, brightness = classify_scene(frame, prev_gray)
                    scenes.append(scene)

                    brightness_list.append(brightness)
                    blur_list.append(blur_score)
                    motion_list.append(motion_score)
                    green_ratio_list.append(green_ratio)

                    prev_gray = gray

                count += 1

            cap.release()

            scenes = list(dict.fromkeys(scenes))

            avg_brightness = np.mean(brightness_list) if brightness_list else 0
            avg_blur = np.mean(blur_list) if blur_list else 0
            avg_motion = np.mean(motion_list) if motion_list else 0
            avg_green_ratio = np.mean(green_ratio_list) if green_ratio_list else 0

            story = generate_story(scenes)
            suggestions = generate_suggestions(avg_brightness, avg_blur, avg_motion, avg_green_ratio)

            session["scenes"] = scenes
            session["story"] = story
            session["suggestions"] = suggestions

            return redirect(url_for("scenes_page"))

    return render_template("index.html")


# ---------------------------------
# Scenes Page
# ---------------------------------
@app.route("/scenes")
def scenes_page():
    scenes = session.get("scenes", [])
    return render_template("scenes.html", scenes=scenes)


# ---------------------------------
# Story Page
# ---------------------------------
@app.route("/story")
def story_page():
    story = session.get("story", "")
    return render_template("story.html", story=story)


# ---------------------------------
# Suggestions Page
# ---------------------------------
@app.route("/suggestions")
def suggestions_page():
    suggestions = session.get("suggestions", [])
    return render_template("suggestions.html", suggestions=suggestions)


# ---------------------------------
# Apply Edit Route (FAST FFmpeg)
# ---------------------------------
@app.route("/apply_edit", methods=["POST"])
def apply_edit():

    edit_type = request.form.get("edit_type").lower()
    input_video = session.get("video_path")

    if not input_video:
        return "No video uploaded!"

    unique_name = f"edited_{int(time.time())}.mp4"
    output_video = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)

    # SPEED SETTINGS
    preset = "-preset ultrafast -crf 28"

    # 1) Sharpen / cinematic sharpness
    if any(word in edit_type for word in ["sharpen", "sharpness"]):
        cmd = f'ffmpeg -y -i "{input_video}" -vf "unsharp=7:7:1.2:7:7:0.0" {preset} "{output_video}"'

    # 2) Warp Stabilizer
    elif any(word in edit_type for word in ["stabilize", "warp", "shake"]):
        cmd = f'ffmpeg -y -i "{input_video}" -vf "deshake" {preset} "{output_video}"'

    # 3) Slow Motion (video + audio)
    elif any(word in edit_type for word in ["slow motion", "slow"]):
        cmd = f'ffmpeg -y -i "{input_video}" -filter_complex "[0:v]setpts=2.0*PTS[v];[0:a]atempo=0.5[a]" -map "[v]" -map "[a]" {preset} "{output_video}"'

    # 4) Brightness & contrast
    elif any(word in edit_type for word in ["brightness and contrast", "adjust brightness"]):
        cmd = f'ffmpeg -y -i "{input_video}" -vf "eq=brightness=0.05:contrast=1.25:saturation=1.1" {preset} "{output_video}"'

    # 5) Warm indoor tone
    elif any(word in edit_type for word in ["warm indoor", "warm tone"]):
        cmd = f'ffmpeg -y -i "{input_video}" -vf "eq=contrast=1.1:saturation=1.3:gamma=1.05,colorbalance=rs=0.05:gs=0.02:bs=-0.02" {preset} "{output_video}"'

    # 6) Fade transitions
    elif "fade" in edit_type:
        cmd = f'ffmpeg -y -i "{input_video}" -vf "fade=t=in:st=0:d=2,fade=t=out:st=5:d=2" {preset} "{output_video}"'

    # 7) Improve audio clarity
    elif any(word in edit_type for word in ["audio clarity", "improve audio"]):
        cmd = f'ffmpeg -y -i "{input_video}" -af "highpass=f=200,lowpass=f=3000,afftdn=nf=-25,volume=1.5" {preset} "{output_video}"'

    # 8) Trim unnecessary scenes (first 10 seconds)
    elif any(word in edit_type for word in ["trim unnecessary", "trim"]):
        cmd = f'ffmpeg -y -i "{input_video}" -ss 0 -t 10 -c copy "{output_video}"'

    # Smooth transitions -> small fade
    elif "smooth transitions" in edit_type:
        cmd = f'ffmpeg -y -i "{input_video}" -vf "fade=t=in:st=0:d=1,fade=t=out:st=5:d=1" {preset} "{output_video}"'

    # Exposure strongly
    elif "increase exposure strongly" in edit_type:
        cmd = f'ffmpeg -y -i "{input_video}" -vf "eq=brightness=0.15:contrast=1.2,hqdn3d=1.5:1.5:6:6" {preset} "{output_video}"'

    else:
        return f"Edit option not supported: {edit_type}"

    subprocess.run(cmd, shell=True)

    return render_template("edited.html", video_file=output_video, edit_name=edit_type)


if __name__ == "__main__":
    app.run(debug=True)