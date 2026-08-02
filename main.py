import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
import numpy as np
import os
import time
import math
import threading

# 1. Initialize Pygame Graphics & High-Performance Audio Mixer Engine
pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
pygame.init()
pygame.mixer.set_num_channels(4)

width, height = 1000, 600
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Air Omnichord Multi-Threaded Portamento Engine")
clock = pygame.time.Clock()

ROOT_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
roots_list = ["C", "D", "E", "F", "G", "A", "B"]

CHORD_FORMULAS = {
    "MAJOR":      [0, 4, 7, 12, 16],
    "MINOR":      [0, 3, 7, 12, 15],
    "DIMINISHED": [0, 3, 6, 12],
    "AUGMENTED":  [0, 4, 8, 12],
    "MAJ 7TH":    [0, 4, 7, 11, 14],
    "MIN 7TH":    [0, 3, 7, 10, 14]
}
qualities_list = list(CHORD_FORMULAS.keys())

def get_chord_frequencies(root, quality):
    c3_fundamental = 130.81 
    base_freq = c3_fundamental * (2.0 ** (ROOT_SEMITONES[root] / 12.0))
    
    frequencies = []
    for semitone in CHORD_FORMULAS[quality]:
        frequencies.append(base_freq * (2.0 ** (semitone / 12.0)))
        
    # FIX: Dynamic padding to guarantee the engine always receives exactly 5 oscillator targets
    while len(frequencies) < 5:
        frequencies.append(0.0) # Zero out the unused oscillator slots explicitly
        
    return frequencies
# --- THREAD-SAFE DYNAMIC PHASE ACCUMULATION SYNTH ENGINE ---
class GlideSynthEngine:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.buffer_size = 512  # Small chunks for lightning-fast responsiveness
        
        self.num_oscillators = 5
        self.current_freqs = np.zeros(self.num_oscillators, dtype=np.float32)
        self.target_freqs = np.zeros(self.num_oscillators, dtype=np.float32)
        self.phases = np.zeros(self.num_oscillators, dtype=np.float32)
        
        self.glide_speed = 0.08  # Smoother glide factor
        self.is_muted = True
        
        # Thread locking mechanism to eliminate read/write data races
        self.lock = threading.Lock()
        
        self.channel = pygame.mixer.Channel(0)
        self.running = True
        
    def update_state(self, target_frequencies, is_muted):
        """Updates internal engine vector targets safely from the main thread."""
        freqs = list(target_frequencies)
        while len(freqs) < self.num_oscillators:
            freqs.append(freqs[-1] if freqs else 0.0)
        
        with self.lock:
            self.target_freqs = np.array(freqs[:self.num_oscillators], dtype=np.float32)
            self.is_muted = is_muted
            
            # Snap frequencies instantly if waking up from a complete mute cycle
            if self.is_muted == False and np.sum(self.current_freqs) == 0:
                self.current_freqs = self.target_freqs.copy()

    def start_audio_worker(self):
        """Spawns an isolated background thread dedicated entirely to audio rendering."""
        threading.Thread(target=self._audio_loop, daemon=True).start()

    def _audio_loop(self):
        """Asynchronous production loop constantly packing the Pygame channel queue."""
        while self.running:
            with self.lock:
                is_muted = self.is_muted
                actual_targets = np.zeros(self.num_oscillators, dtype=np.float32) if is_muted else self.target_freqs
                # Process exponential interpolation values smoothly
                self.current_freqs += (actual_targets - self.current_freqs) * self.glide_speed
                current_freqs_copy = self.current_freqs.copy()

            output_wave = np.zeros(self.buffer_size, dtype=np.float32)
            
            # Vectorized continuous wave generation
            for i in range(self.num_oscillators):
                freq = current_freqs_copy[i]
                if freq < 20.0:
                    continue
                
                phase_step = (2.0 * np.pi * freq) / self.sample_rate
                sample_phases = self.phases[i] + np.arange(self.buffer_size) * phase_step
                self.phases[i] = (self.phases[i] + self.buffer_size * phase_step) % (2.0 * np.pi)
                
                square = np.sign(np.sin(sample_phases))
                triangle_sub = 2.0 * np.abs(2.0 * ((sample_phases * 0.5) % (2.0 * np.pi)) / (2.0 * np.pi) - 1.0) - 1.0
                output_wave += (square * 0.35) + (triangle_sub * 0.25)
                
            # Warm saturation clipping
            output_wave = np.tanh(output_wave / (self.num_oscillators * 0.75))
            
            # Build 16-Bit Dual-Channel Stereo Signed Output Matrices
            stereo_out = np.vstack((output_wave, output_wave)).T
            raw_pcm_chunk = (stereo_out * 12000).astype(np.int16)
            
            chunk_sound = pygame.mixer.Sound(buffer=raw_pcm_chunk.tobytes())
            
            # Keep queue continuously saturated to shield against tracking frame latency drops
            while self.channel.get_queue() and self.running:
                time.sleep(0.001)
                
            if not self.running:
                break
                
            self.channel.queue(chunk_sound)
            if not self.channel.get_busy() and not is_muted:
                self.channel.play(chunk_sound)

# Instantiate and fire background audio thread
synth = GlideSynthEngine()
synth.start_audio_worker()

# 2. Verify MediaPipe Model Footprints Framework
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe model weights framework...")
    import urllib.request
    import ssl
    context = ssl._create_unverified_context()
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    with urllib.request.urlopen(url, context=context) as response, open(MODEL_PATH, 'wb') as out_file:
        out_file.write(response.read())

base_options = python.BaseOptions(model_asset_path=MODEL_PATH, delegate=python.BaseOptions.Delegate.CPU)
options = vision.HandLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_hands=2)
landmarker = vision.HandLandmarker.create_from_options(options)

# Initialize Capture Device
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
start_time = time.time()

# 3. Typography Architecture Design Setup (Clean Monochrome Premium)
font = pygame.font.SysFont("Helvetica", 22, bold=False)
small_font = pygame.font.SysFont("Helvetica", 14, bold=False)

def draw_premium_text(surface, text, font_obj, color, center_pos):
    """Renders high-contrast drop-shadow typography onto dynamic video buffers."""
    text_str = str(text).upper()
    
    # Shadow substrate layer
    shadow_surface = font_obj.render(text_str, True, (0, 0, 0))
    shadow_rect = shadow_surface.get_rect(center=(center_pos[0] + 1, center_pos[1] + 1))
    surface.blit(shadow_surface, shadow_rect)
    
    # Text asset face layer
    text_surface = font_obj.render(text_str, True, color)
    text_rect = text_surface.get_rect(center=center_pos)
    surface.blit(text_surface, text_rect)

# Hysteresis Filter State Machine Registers
consecutive_mute_frames = 0
MUTE_THRESHOLD_FRAMES = 5

current_root = "C"
current_quality = "MAJOR"

# Rigid Interface Geometry Parameters
dial_radius = 180
center_core_radius = 45 
left_dial_center = (280, 300)
right_dial_center = (720, 300)

print("Thread-Isolated Omnichord Engine Live! Press ESC to exit.")

running = True
while running and cap.isOpened():
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False
            synth.running = False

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
    except Exception:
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

    raw_hands = []
    if results.hand_landmarks:
        for landmarks in results.hand_landmarks:
            index_tip = landmarks[8]
            cx = max(0, min(width - 1, int(index_tip.x * width)))
            cy = max(0, min(height - 1, int(index_tip.y * height)))
            raw_hands.append((cx, cy))
            active_pointers.append((cx, cy))

    # SORT HORIZONTALLY TO STABILIZE DOCK VECTOR INDEX ASSIGNMENTS
    sorted_hands = sorted(raw_hands, key=lambda hand: hand[0])

    left_hand_coord = None
    right_hand_coord = None

    if len(sorted_hands) == 1:
        h_x, h_y = sorted_hands[0]
        if h_x < width // 2:
            left_hand_coord = (h_x, h_y)
        else:
            right_hand_coord = (h_x, h_y)
    elif len(sorted_hands) >= 2:
        left_hand_coord = sorted_hands[0]
        right_hand_coord = sorted_hands[-1]

    # Process Left Hand Interactions (Scale Matrix Roots)
    if left_hand_coord:
        lx = left_hand_coord[0] - left_dial_center[0]
        ly = left_hand_coord[1] - left_dial_center[1]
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

    # Process Right Hand Interactions (Chord Qualities Matrix)
    if right_hand_coord:
        rx = right_hand_coord[0] - right_dial_center[0]
        ry = right_hand_coord[1] - right_dial_center[1]
        r_dist = math.hypot(rx, ry)
        
        if r_dist <= dial_radius:
            right_hand_active_in_dial = True
            if r_dist <= center_core_radius:
                right_core_major_active = True
                detected_quality = "MAJOR"
            else:
                r_angle = math.degrees(math.atan2(ry, rx))
                if r_angle < 0:
                    r_angle += 360
                r_sector_angle = 360 / len(qualities_list)
                r_sector_idx = int(r_angle // r_sector_angle)
                if 0 <= r_sector_idx < len(qualities_list):
                    detected_quality = qualities_list[r_sector_idx]

    # Hysteresis Filter Logic Sequences
    frame_wants_mute = left_core_mute_active or (not left_hand_active_in_dial) or (not right_hand_active_in_dial)
    if frame_wants_mute:
        consecutive_mute_frames += 1
    else:
        consecutive_mute_frames = 0
        
    should_stop_audio = (consecutive_mute_frames >= MUTE_THRESHOLD_FRAMES)

    if not should_stop_audio:
        current_root = detected_root
        current_quality = detected_quality

    # --- HUD SURFACE DRAW PASSES ---
    hud_surface = pygame.Surface((width, height), pygame.SRCALPHA)
    left_core_color = (255, 255, 255, 220) if left_core_mute_active else (0, 0, 0, 160)
    right_core_color = (255, 255, 255, 220) if right_core_major_active else (0, 0, 0, 160)

    # Visual Component: Left Dial Layout
    pygame.draw.circle(hud_surface, (0, 0, 0, 140), left_dial_center, dial_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 50), left_dial_center, dial_radius, 1)
    pygame.draw.circle(hud_surface, left_core_color, left_dial_center, center_core_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 90), left_dial_center, center_core_radius, 1)
    
    lbl_stop_l_color = (0, 0, 0) if left_core_mute_active else (255, 255, 255)
    draw_premium_text(hud_surface, "OFF", small_font, lbl_stop_l_color, left_dial_center)
    
    l_sector_angle = 360 / len(roots_list)
    for idx, r_name in enumerate(roots_list):
        is_chosen = (current_root == r_name and not should_stop_audio)
        angle_rad = math.radians(idx * l_sector_angle)
        line_x = left_dial_center[0] + dial_radius * math.cos(angle_rad)
        line_y = left_dial_center[1] + dial_radius * math.sin(angle_rad)
        pygame.draw.line(hud_surface, (255, 255, 255, 25), left_dial_center, (int(line_x), int(line_y)), 1)
        
        mid_angle = math.radians((idx + 0.5) * l_sector_angle)
        text_x = left_dial_center[0] + (dial_radius * 0.65) * math.cos(mid_angle)
        text_y = left_dial_center[1] + (dial_radius * 0.65) * math.sin(mid_angle)
        
        r_color = (255, 255, 255) if is_chosen else (140, 140, 140)
        draw_premium_text(hud_surface, r_name, font, r_color, (int(text_x), int(text_y)))

    # Visual Component: Right Dial Layout
    pygame.draw.circle(hud_surface, (0, 0, 0, 140), right_dial_center, dial_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 50), right_dial_center, dial_radius, 1)
    pygame.draw.circle(hud_surface, right_core_color, right_dial_center, center_core_radius)
    pygame.draw.circle(hud_surface, (255, 255, 255, 90), right_dial_center, center_core_radius, 1)
    
    lbl_stop_r_color = (0, 0, 0) if right_core_major_active else (255, 255, 255)
    draw_premium_text(hud_surface, "MAJOR", small_font, lbl_stop_r_color, right_dial_center)

    r_sector_angle = 360 / len(qualities_list)
    for idx, q_name in enumerate(qualities_list):
        is_chosen = (current_quality == q_name and not should_stop_audio)
        angle_rad = math.radians(idx * r_sector_angle)
        line_x = right_dial_center[0] + dial_radius * math.cos(angle_rad)
        line_y = right_dial_center[1] + dial_radius * math.sin(angle_rad)
        pygame.draw.line(hud_surface, (255, 255, 255, 25), right_dial_center, (int(line_x), int(line_y)), 1)
        
        mid_angle = math.radians((idx + 0.5) * r_sector_angle)
        text_x = right_dial_center[0] + (dial_radius * 0.65) * math.cos(mid_angle)
        text_y = right_dial_center[1] + (dial_radius * 0.65) * math.sin(mid_angle)
        
        q_color = (255, 255, 255) if is_chosen else (140, 140, 140)
        draw_premium_text(hud_surface, q_name, small_font, q_color, (int(text_x), int(text_y)))

    # Minimalist Indicator Target Tracking Dots
    for (pt_x, pt_y) in active_pointers:
        pygame.draw.circle(hud_surface, (255, 255, 255, 240), (pt_x, pt_y), 5)
        pygame.draw.circle(hud_surface, (0, 0, 0, 255), (pt_x, pt_y), 2)

    # Master Text Information Substrate Header Rect
    panel_surf = pygame.Surface((360, 44), pygame.SRCALPHA)
    panel_surf.fill((0, 0, 0, 180)) 
    pygame.draw.rect(panel_surf, (255, 255, 255, 40), (0, 0, 360, 44), 1, border_radius=4)
    hud_surface.blit(panel_surf, (width // 2 - 180, 20))

    display_msg = "MUTED" if should_stop_audio else f"{current_root} {current_quality}"
    draw_premium_text(hud_surface, display_msg, font, (255, 255, 255), (width // 2, 42))

    screen.blit(hud_surface, (0, 0))

    # --- DISPATCH FREQUENCY SET TO ISOLATED BACKGROUND VOICE CLASS ---
    target_freqs = get_chord_frequencies(current_root, current_quality)
    synth.update_state(target_freqs, should_stop_audio)

    pygame.display.flip()
    clock.tick(30)

# Clean shutdown operations
synth.running = False
cap.release()
landmarker.close()
pygame.quit()
