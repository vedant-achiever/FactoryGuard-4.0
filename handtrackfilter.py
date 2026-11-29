import os, warnings, cv2, time, urllib.request, numpy as np
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "ai_models" / "hand_landmarker.task"


def ensure_hand_landmarker_model(model_path=DEFAULT_MODEL_PATH):
    """Ensures the MediaPipe HandLandmarker .task model exists locally."""
    model_path = Path(model_path)
    if model_path.exists():
        return str(model_path)
    fallback_path = BASE_DIR / "hand_landmarker.task"
    if fallback_path.exists():
        return str(fallback_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand landmarker model to {model_path}...")
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, model_path)
    return str(model_path)


def _landmarks(hand):
    return hand.landmark if hasattr(hand, "landmark") else hand


def _ordered_hand_pair(hl):
    l0, l1 = _landmarks(hl[0]), _landmarks(hl[1])
    return (l0, l1) if l0[0].x < l1[0].x else (l1, l0)


def is_fist(hand):
    lm = _landmarks(hand)
    return sum(1 for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)]
               if ((lm[t].x - lm[0].x)**2 + (lm[t].y - lm[0].y)**2) < ((lm[p].x - lm[0].x)**2 + (lm[p].y - lm[0].y)**2)) >= 3


def get_hand_circle(hand, w, h):
    """Calculates the exact minimum enclosing circle snugly covering palm and fingertips."""
    pts = np.array([(int(p.x * w), int(p.y * h)) for p in _landmarks(hand)], dtype=np.float32)
    (cx, cy), rad = cv2.minEnclosingCircle(pts)
    return (int(cx), int(cy)), int(rad)


def apply_doctor_strange_magic(frame, hl, w, h):
    """Renders authentic rotating Doctor Strange Eldritch Mandala Shields on each hand independently."""
    t = time.time() * 2.5
    magic_layer = cv2.applyColorMap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_AUTUMN)

    for hnd in hl:
        (cx, cy), rad = get_hand_circle(hnd, w, h)
        if rad <= 10: continue

        cv2.circle(magic_layer, (cx, cy), rad, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(magic_layer, (cx, cy), int(rad * 0.85), (0, 165, 255), 2, cv2.LINE_AA)
        cv2.circle(magic_layer, (cx, cy), int(rad * 0.6), (0, 215, 255), 1, cv2.LINE_AA)
        cv2.circle(magic_layer, (cx, cy), int(rad * 0.28), (0, 255, 255), 2, cv2.LINE_AA)

        for i in range(8):
            ang = t + i * (np.pi / 4)
            px = int(cx + rad * 0.85 * np.cos(ang))
            py = int(cy + rad * 0.85 * np.sin(ang))
            cv2.line(magic_layer, (cx, cy), (px, py), (0, 140, 255), 1, cv2.LINE_AA)
            cv2.circle(magic_layer, (px, py), 4, (0, 255, 255), cv2.FILLED)

        sq1 = [(int(cx + rad * 0.6 * np.cos(t + j * np.pi / 2)),
                int(cy + rad * 0.6 * np.sin(t + j * np.pi / 2))) for j in range(4)]
        sq2 = [(int(cx + rad * 0.6 * np.cos(t + np.pi / 4 + j * np.pi / 2)),
                int(cy + rad * 0.6 * np.sin(t + np.pi / 4 + j * np.pi / 2))) for j in range(4)]

        cv2.polylines(magic_layer, [np.array(sq1, dtype=np.int32)], True, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.polylines(magic_layer, [np.array(sq2, dtype=np.int32)], True, (0, 180, 255), 2, cv2.LINE_AA)

    return magic_layer


# ==============================================================================
# Filter Transformation Library
# ==============================================================================
def filter_manga(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 3)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def filter_yellow_cartoon(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    color = cv2.bilateralFilter(img, 7, 200, 200)
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] * 0.3 + 22).astype(np.uint8)  # yellow hue
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255).astype(np.uint8)
    yellow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.bitwise_and(yellow, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def filter_ghibli(img):
    smooth = cv2.bilateralFilter(img, 7, 150, 150)
    lut = np.clip((smooth / 255.0) ** 0.85 * 255 + 15, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(lut, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.3, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def filter_picasso(img):
    quant = (img // 64) * 64 + 32
    edges = cv2.Canny(cv2.GaussianBlur(img, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    res = quant.copy()
    res[edges == 255] = [0, 0, 0]
    return res


def filter_van_gogh(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vg_map = cv2.applyColorMap(gray, cv2.COLORMAP_OCEAN)
    smooth = cv2.bilateralFilter(img, 7, 200, 200)
    return cv2.addWeighted(smooth, 0.6, vg_map, 0.4, 0)


def filter_neon_nostalgia(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    neon = cv2.applyColorMap(gray, cv2.COLORMAP_MAGMA)
    edges = cv2.Canny(img, 60, 140)
    neon[edges > 0] = [255, 255, 0]
    return neon


def filter_bee_hive(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = 18  # Honey Amber
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.6 + 35, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.15, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def filter_scifi_anime(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    holo = cv2.applyColorMap(gray, cv2.COLORMAP_SUMMER)
    edges = cv2.Canny(img, 50, 130)
    holo[edges > 0] = [0, 255, 255]
    return holo


def filter_classic_anime(img):
    color = cv2.bilateralFilter(img, 7, 200, 200)
    quant = (color // 48) * 48 + 24
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 7), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    return cv2.bitwise_and(quant, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def filter_cyborgs(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    metallic = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    edges = cv2.Canny(img, 70, 150)
    metallic[edges > 0] = [0, 0, 255]  # Red cybernetic laser circuits
    return metallic


def filter_zombies(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = 45  # Sickly greenish-gray
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.55, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.85, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def filter_super_hero(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gold = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    edges = cv2.Canny(img, 60, 140)
    gold[edges > 0] = [255, 220, 0]  # Arc reactor cyan glow
    return gold


def filter_blocky(img):
    h, w = img.shape[:2]
    h_s, w_s = max(1, h // 22), max(1, w // 22)
    small = cv2.resize(img, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def filter_golden_hour(img):
    b, g, r = cv2.split(img.astype(np.float32))
    r = np.clip(r * 1.25 + 20, 0, 255)
    g = np.clip(g * 1.08 + 10, 0, 255)
    b = np.clip(b * 0.8 - 10, 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def filter_kpop(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] * 0.4 + 145) % 180  # Vibrant Pink / Lavender
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4 + 20, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.15 + 15, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def filter_wild_west(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sepia = np.zeros_like(img)
    sepia[:, :, 0] = np.clip(gray * 0.5, 0, 255)
    sepia[:, :, 1] = np.clip(gray * 0.75, 0, 255)
    sepia[:, :, 2] = np.clip(gray * 0.95, 0, 255)
    return sepia


def filter_pirates(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_WINTER)


def filter_mythic(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TWILIGHT if hasattr(cv2, 'COLORMAP_TWILIGHT') else cv2.COLORMAP_BONE)


def filter_football(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


# Complete Catalog of 22 Aesthetic Filters
FILTERS = [
    ("Doctor Strange", lambda m, hl, w, h: apply_doctor_strange_magic(m, hl, w, h)),
    ("Bee Hive", lambda m, hl, w, h: filter_bee_hive(m)),
    ("Yellow Cartoon", lambda m, hl, w, h: filter_yellow_cartoon(m)),
    ("Manga", lambda m, hl, w, h: filter_manga(m)),
    ("Ghibli Inspired", lambda m, hl, w, h: filter_ghibli(m)),
    ("Sci-fi Anime", lambda m, hl, w, h: filter_scifi_anime(m)),
    ("Classic Anime", lambda m, hl, w, h: filter_classic_anime(m)),
    ("Neon Nostalgia", lambda m, hl, w, h: filter_neon_nostalgia(m)),
    ("Picasso", lambda m, hl, w, h: filter_picasso(m)),
    ("Van Gogh", lambda m, hl, w, h: filter_van_gogh(m)),
    ("Pirates", lambda m, hl, w, h: filter_pirates(m)),
    ("Cyborgs", lambda m, hl, w, h: filter_cyborgs(m)),
    ("War Zone", lambda m, hl, w, h: filter_wild_west(m)),
    ("Zombies", lambda m, hl, w, h: filter_zombies(m)),
    ("Mythic", lambda m, hl, w, h: filter_mythic(m)),
    ("Wild West", lambda m, hl, w, h: filter_wild_west(m)),
    ("Blocky", lambda m, hl, w, h: filter_blocky(m)),
    ("Super Hero", lambda m, hl, w, h: filter_super_hero(m)),
    ("Golden Hour", lambda m, hl, w, h: filter_golden_hour(m)),
    ("K-pop", lambda m, hl, w, h: filter_kpop(m)),
    ("Football", lambda m, hl, w, h: filter_football(m)),
    ("Animation", lambda m, hl, w, h: cv2.bilateralFilter(m, 9, 250, 250)),
]


def run_holistic_tracker(camera_id=0, track_face=False, track_body=False, track_fingers=True, enable_filters=True, nodraw=True):
    model_path = ensure_hand_landmarker_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    hands = vision.HandLandmarker.create_from_options(options)
    draw, styles = vision.drawing_utils, vision.drawing_styles

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 10000)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 10000)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    cur_f, was_fist, prev_time, last_ts = 0, False, 0, -1
    chain = [4, 8, 12, 16, 20, 0]
    colors = [(0, 255, 255), (255, 255, 0), (0, 255, 0), (255, 0, 255), (0, 165, 255), (200, 200, 200)]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(last_ts + 1, int(time.monotonic() * 1000))
        last_ts = ts_ms
        res = hands.detect_for_video(mp_image, ts_ms)
        hl = res.hand_landmarks or []

        # Fist gesture to change filter
        fist_now = any(is_fist(hnd) for hnd in hl)
        if enable_filters and fist_now and not was_fist:
            cur_f = (cur_f + 1) % len(FILTERS)
        was_fist = fist_now

        is_doc_strange = (FILTERS[cur_f][0] == "Doctor Strange")

        # 1. Apply Palm + Fingertips Circular Filter & Connecting Mesh
        if enable_filters and track_fingers and hl:
            mask = np.zeros((h, w), dtype=np.uint8)

            # Circular shape on each hand independently
            for hnd in hl:
                center, radius = get_hand_circle(hnd, w, h)
                cv2.circle(mask, center, radius, 255, cv2.FILLED)

            # Connecting crossover ribbons between both hands (disabled for Doctor Strange)
            if len(hl) == 2 and not is_doc_strange:
                h1, h2 = _ordered_hand_pair(hl)
                for i in range(len(chain)):
                    ia, ib = chain[i], chain[(i + 1) % len(chain)]
                    quad = np.array([(int(h1[ia].x * w), int(h1[ia].y * h)), (int(h2[ia].x * w), int(h2[ia].y * h)),
                                     (int(h2[ib].x * w), int(h2[ib].y * h)), (int(h1[ib].x * w), int(h1[ib].y * h))], dtype=np.int32)
                    cv2.fillPoly(mask, [quad], 255)

            if np.any(mask):
                filtered = FILTERS[cur_f][1](frame, hl, w, h)
                frame[mask == 255] = filtered[mask == 255]

        # 2. Draw Skeleton / Hand Circle ONLY if nodraw is False
        if not nodraw and track_fingers and hl:
            for hnd in hl:
                draw.draw_landmarks(
                    frame,
                    _landmarks(hnd),
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    styles.get_default_hand_landmarks_style(),
                    styles.get_default_hand_connections_style(),
                )
                center, radius = get_hand_circle(hnd, w, h)
                cv2.circle(frame, center, radius, (0, 255, 255), 2, cv2.LINE_AA)

            # Connecting lines between both hands (disabled for Doctor Strange)
            if len(hl) == 2 and not is_doc_strange:
                h1, h2 = _ordered_hand_pair(hl)
                for idx, col in zip(chain, colors):
                    p1, p2 = (int(h1[idx].x * w), int(h1[idx].y * h)), (int(h2[idx].x * w), int(h2[idx].y * h))
                    cv2.line(frame, p1, p2, col, 2, cv2.LINE_AA)
                    cv2.circle(frame, p1, 5, col, cv2.FILLED)
                    cv2.circle(frame, p2, 5, col, cv2.FILLED)

        # FPS & HUD
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)} | {w}x{h} | Draw: {'OFF' if nodraw else 'ON'}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if enable_filters and track_fingers:
            filter_name = FILTERS[cur_f][0]
            fist_tag = " [FIST!]" if fist_now else ""
            cv2.putText(frame, f"[{cur_f+1}/{len(FILTERS)}] {filter_name}{fist_tag} (Fist/n/p/'f' to change)", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255) if fist_now else (0, 255, 255), 2)

        cv2.imshow("Aesthetic Filters & Hand Mesh Tracker - 'q' to Quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): break
        elif key == ord("d"): nodraw = not nodraw
        elif (key == ord("f") or key == ord("n") or key == 32) and enable_filters:
            cur_f = (cur_f + 1) % len(FILTERS)
        elif key == ord("p") and enable_filters:
            cur_f = (cur_f - 1) % len(FILTERS)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_holistic_tracker(camera_id=0, track_face=False, track_body=False, track_fingers=True, enable_filters=True, nodraw=True)
