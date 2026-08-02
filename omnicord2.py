import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
import numpy as np
import os
import time
import math

# 1. Initialize Pygame Graphics & High-Performance Audio Mixer Engine
pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=256)
pygame.init()
pygame.mixer.set_num_channels(8)

width, height = 1000, 600
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Air Omnichord Smooth Translucent Engine")
clock = pygame.time.Clock()

# SCALE FORMULAS (Rooted from C3 continuously upwards within the same octave)
ROOT_SEMITONES = {
    "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11
}
roots_list = ["C", "D", "E", "F", "G", "A", "B"]

CHORD_FORMULAS = {
    "Major":      [0, 4, 7, 12, 16],
    "Minor":      [0, 3, 7, 12, 15],
    "Diminished": [0, 3, 6, 12],
    "Augmented":  [0, 4, 8, 12],
    "Maj 7th":    [0, 4, 7, 11, 14],
    "Min 7th":    [0, 3, 7, 10, 14]
}
qualities_list = list(CHORD_FORMULAS.keys())

def get_chord_frequencies(root, quality):
    c3_fundamental = 130.81 
    base_freq = c3_fundamental * (2.0 ** (ROOT_SEMITONES[root] / 12.0))
    
    frequencies = []
    for semitone in CHORD_FORMULAS[quality]:
        frequencies.append(base_freq * (2.0 ** (semitone / 12.0)))
    return frequencies

# --- STABLE VINTAGE GRUNGE AUDIO TONE ENGINE ---
def generate_ambient_pad_loop(frequencies, sample_rate=44100):
    duration = 4.0  
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    mixed_wave = np.zeros_like(t)
    
    hardware_drift = 1.0 
    
    for base_f in frequencies:
        square = np.sign(np.sin(2 * np.pi * base_f * hardware_drift * t))
        triangle_sub = 2.0 * np.abs(2.0 * ((base_f * 0.5) * hardware_drift * t % 1.0) - 1.0) - 1.0
        mixed_wave += (square * 0.50) + (triangle_sub * 0.35)
        
    mixed_wave = mixed_wave / (len(frequencies) * 1.2)
    
    drive = 1.5
    saturated_wave = np.tanh(mixed_wave * drive)
    
    window_len = 24
    padded_wave = np.pad(saturated_wave, (window_len, 0), mode='edge')
    filtered_wave = np.convolve(padded_wave, np.ones(window_len)/window_len, mode='valid')
    
    left_channel = filtered_wave.copy()
    right_channel = filtered_wave.copy()
    
    fade_len = int(sample_rate * 0.15)
    fade_in = np.sin(np.linspace(0, np.pi/2, fade_len))
    fade_out = np.cos(np.linspace(0, np.pi/2, fade_len))
    
    left_channel[:fade_len] = left_channel[:fade_len] * fade_in + left_channel[-fade_len:] * fade_out
    right_channel[:fade_len] = right_channel[:fade_len] * fade_in + right_channel[-fade_len:] * fade_out
    left_channel[-fade_len:] = left_channel[:fade_len]
    right_channel[-fade_len:] = right_channel[:fade_len]
    
    stereo_wave = np.vstack((left_channel, right_channel)).T
    audio_bytes = (stereo_wave * 13000).astype(np.int16).tobytes()
    return pygame.mixer.Sound(buffer=audio_bytes)

# --- RAM PRE-CACHING LOGIC MATRIX ---
print("PRE-CACHING SECURE WAVEFORMS... PLEASE WAIT A MOMENT.")
CHORD_CACHE = {}
for r in roots_list:
    for q in qualities_list:
        sig = f"{r}_{q}"
        freqs = get_chord_frequencies(r, q)
        CHORD_CACHE[sig] = generate_ambient_pad_loop(freqs)
print("ALL WAVEFORMS CACHED SECURELY INTO SYSTEM RAM.")

# 2. Verify model weights framework
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe model weights framework...")
    import urllib.request
    import ssl
    context = ssl._create_unverified_context()
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    with urllib.request.urlopen(url, context=context) as response, open(MODEL_PATH, 'wb') as out_file:
        out_file.write(response.read())

# 3. Configure Multi-Hand Pipeline
base_options = python.BaseOptions(model_asset_path=MODEL_PATH, delegate=python.BaseOptions.Delegate.CPU)
options = vision.HandLandmarkerOptions(
    base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_hands=2
)
landmarker = vision.HandLandmarker.create_from_options(options)

# 4. Initialize Hardware Capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

start_time = time.time()

# REFINED UPGRADED SANS-SERIF TYPOGRAPHY ALIGNMENT
font = pygame.font.SysFont("Helvetica", 20, bold=False)
small_font = pygame.font.SysFont("Helvetica", 13, bold=False)

# ULTRA-SMOOTH TEXT BLITTER COMPONENT
def draw_smooth_text(surface, text, font_obj, color, center_pos):
    """Renders text cleanly onto an opaque substrate buffer before blitting to eliminate alpha edge distortion."""
    text_raw = font_obj.render(text, True, color)
    text_rect = text_raw.get_rect()
    
    # Generate an isolated solid buffer surface to stabilize antialiasing vectors cleanly
    temp_surf = pygame.Surface((text_rect.width + 4, text_rect.height + 4))
    # Pick a flat chroma background color opposing the target ink
    bg_chroma = (255, 0, 255) if color != (255, 0, 255) else (0, 0, 0)
    temp_surf.fill(bg_chroma)
    temp_surf.set_colorkey(bg_chroma)
    
    temp_surf.blit(text_raw, (2, 2))
    dest_rect = temp_surf.get_rect(center=center_pos)
    surface.blit(temp_surf, dest_rect)

channel_A = pygame.mixer.Channel(0)
channel_B = pygame.mixer.Channel(1)
current_active_channel = channel_A

active_chord_signature = None
stop_triggered = False

consecutive_mute_frames = 0
MUTE_THRESHOLD_FRAMES = 5

current_root = "C"
current_quality = "Major"

# Layout Dimensions
dial_radius = 180
center_core_radius = 45 
left_dial_center = (280, height // 2)
right_dial_center = (width - 280, height // 2)

print("HUD Monochrome Crossfade Engine Live! Press ESC to close.")

running = True
while running and cap.isOpened():
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    success, raw_frame = cap.read()
    if not success:
        continue

    mirrored_frame = cv2.flip(raw_frame, 1)
    resized_frame = cv2.resize(mirrored_frame, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)
    
    try:
        results = landmarker.detect_for_video(mp_image, timestamp_ms)
    except Exception as e:
        continue

    pygame_frame = np.transpose(rgb_frame, (1, 0, 2))
    frame_surface = pygame.surfarray.make_surface(pygame_frame)
    screen.blit(frame_surface, (0, 0))

    detected_root = current_root
    detected_quality = current_quality
    active_pointers = []
    
    left_hand_active_in_dial = False
    right_hand_active_in_dial = False
    left_core_mute_active = False
    right_core_major_active = False

    # Extract and spatially sort incoming hand positions
    raw_hands = []
    if results.hand_landmarks:
        for landmarks in results.hand_landmarks:
            index_tip = landmarks[8]
            cx = max(0, min(width - 1, int(index_tip.x * width)))
            cy = max(0, min(height - 1, int(index_tip.y * height)))
            raw_hands.append((cx, cy))
            active_pointers.append((cx, cy))

    sorted_hands = sorted(raw_hands, key=lambda hand: hand[0])

    # --- ADVANCED SPATIAL BOUNDARY DETECTOR ---
    for (cx, cy) in sorted_hands:
        if cx < width // 2:
            lx = cx - left_dial_center[0]
            ly = cy - left_dial_center[1]
            l_dist = math.hypot(lx, ly)
            
            if l_dist <= dial_radius:
                left_hand_active_in_dial = True
                if l_dist <= center_core_radius:
                    left_core_mute_active = True
                else:
                    l_angle = math.degrees(math.atan2(ly, lx))
                    if l_angle < 0:
                        l_angle += 360
                    l_sector_angle = 360 / len(roots_list)
                    l_sector_idx = int(l_angle // l_sector_angle)
                    if 0 <= l_sector_idx < len(roots_list):
                        detected_root = roots_list[l_sector_idx]
        else:
            rx = cx - right_dial_center[0]
            ry = cy - right_dial_center[1]
            r_dist = math.hypot(rx, ry)
            
            if r_dist <= dial_radius:
                right_hand_active_in_dial = True
                if r_dist <= center_core_radius:
                    right_core_major_active = True
                    detected_quality = "Major"
                else:
                    r_angle = math.degrees(math.atan2(ry, rx))
                    if r_angle < 0:
                        r_angle += 360
                    r_sector_angle = 360 / len(qualities_list)
                    r_sector_idx = int(r_angle // r_sector_angle)
                    if 0 <= r_sector_idx < len(qualities_list):
                        detected_quality = qualities_list[r_sector_idx]

    # --- HYSTERESIS STABILITY FILTER ---
    frame_wants_mute = left_core_mute_active or (not left_hand_active_in_dial) or (not right_hand_active_in_dial)
    if frame_wants_mute:
        consecutive_mute_frames += 1
    else:
        consecutive_mute_frames = 0
        
    should_stop_audio = (consecutive_mute_frames >= MUTE_THRESHOLD_FRAMES)

    if not should_stop_audio:
        current_root = detected_root
        current_quality = detected_quality

    # --- TRANSLUCENT HUD SURFACE GENERATION ---
    hud_surface = pygame.Surface((width, height), pygame.SRCALPHA)
    left_core_color = (255, 255, 255, 220) if left_core_mute_active else (0, 0, 0, 160)
    right_core_color = (255, 255, 255, 220) if right_core_major_active else (0, 0, 0, 160)

    # --- UI RENDER: LEFT ROOT DIAL ---
    pygame.draw.circle(hud_surface, (0, 0, 0, 130), left_dial_center, dial_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 90), left_dial_center, dial_radius, 2)
    pygame.draw.circle(hud_surface, left_core_color, left_dial_center, center_core_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 120), left_dial_center, center_core_radius, 2)
    
    # Render smooth center text markers
    lbl_stop_l_color = (0, 0, 0) if left_core_mute_active else (255, 255, 255)
    draw_smooth_text(hud_surface, "OFF", small_font, lbl_stop_l_color, left_dial_center)
    
    l_sector_angle = 360 / len(roots_list)
    for idx, r_name in enumerate(roots_list):
        is_chosen = (current_root == r_name and not should_stop_audio)
        angle_rad = math.radians(idx * l_sector_angle)
        line_x = left_dial_center[0] + dial_radius * math.cos(angle_rad)
        line_y = left_dial_center[1] + dial_radius * math.sin(angle_rad)
        pygame.draw.line(hud_surface, (255, 255, 255, 40), left_dial_center, (line_x, line_y), 1)
        
        mid_angle = math.radians((idx + 0.5) * l_sector_angle)
        text_x = left_dial_center[0] + (dial_radius * 0.65) * math.cos(mid_angle)
        text_y = left_dial_center[1] + (dial_radius * 0.65) * math.sin(mid_angle)
        
        r_color = (255, 255, 255) if is_chosen else (180, 180, 180)
        draw_smooth_text(hud_surface, r_name, font, r_color, (int(text_x), int(text_y)))

    # --- UI RENDER: RIGHT QUALITY DIAL ---
    pygame.draw.circle(hud_surface, (0, 0, 0, 130), right_dial_center, dial_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 90), right_dial_center, dial_radius, 2)
    pygame.draw.circle(hud_surface, right_core_color, right_dial_center, center_core_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 120), right_dial_center, center_core_radius, 2)
    
    lbl_stop_r_color = (0, 0, 0) if right_core_major_active else (255, 255, 255)
    draw_smooth_text(hud_surface, "MAJOR", small_font, lbl_stop_r_color, right_dial_center)

    r_sector_angle = 360 / len(qualities_list)
    for idx, q_name in enumerate(qualities_list):
        is_chosen = (current_quality == q_name and not should_stop_audio)
        angle_rad = math.radians(idx * r_sector_angle)
        line_x = right_dial_center[0] + dial_radius * math.cos(angle_rad)
        line_y = right_dial_center[1] + dial_radius * math.sin(angle_rad)
        pygame.draw.line(hud_surface, (255, 255, 255, 40), right_dial_center, (line_x, line_y), 1)
        
        mid_angle = math.radians((idx + 0.5) * r_sector_angle)
        text_x = right_dial_center[0] + (dial_radius * 0.65) * math.cos(mid_angle)
        text_y = right_dial_center[1] + (dial_radius * 0.65) * math.sin(mid_angle)
        
        q_color = (255, 255, 255) if is_chosen else (180, 180, 180)
        draw_smooth_text(hud_surface, q_name, small_font, q_color, (int(text_x), int(text_y)))

    # Render tracking markers
    for (pt_x, pt_y) in active_pointers:
        pygame.draw.circle(hud_surface, (255, 255, 255, 220), (pt_x, pt_y), 10)
        pygame.draw.circle(hud_surface, (0, 0, 0, 255), (pt_x, pt_y), 4)

    # Global Top Banner UI Panel Configuration
    panel_surf = pygame.Surface((340, 50), pygame.SRCALPHA)
    panel_surf.fill((0, 0, 0, 180)) 
    pygame.draw.rect(panel_surf, (255, 255, 255, 200), (0, 0, 340, 50), 2, border_radius=6)
    hud_surface.blit(panel_surf, (width // 2 - 170, 15))

    display_msg = "MUTED" if should_stop_audio else f"{current_root} {current_quality}"
    draw_smooth_text(hud_surface, display_msg, font, (255, 255, 255), (width // 2, 40))

    screen.blit(hud_surface, (0, 0))

    # --- ZERO-LATENCY INTERPOLATED AUDIO STREAM CROSSFADER ---
    if should_stop_audio:
        if not stop_triggered:
            channel_A.fadeout(200)
            channel_B.fadeout(200)
            active_chord_signature = None
            stop_triggered = True
    else:
        stop_triggered = False
        chord_sig = f"{current_root}_{current_quality}"
        if chord_sig != active_chord_signature:
            synth_loop = CHORD_CACHE[chord_sig]
            
            current_active_channel.fadeout(400)
            
            if current_active_channel == channel_A:
                current_active_channel = channel_B
            else:
                current_active_channel = channel_A
                
            current_active_channel.play(synth_loop, loops=-1, fade_ms=350)
            active_chord_signature = chord_sig

    pygame.display.flip()
    clock.tick(30)

cap.release()
landmarker.close()
pygame.quit()