import os, sys, cv2, joblib, threading, time, pandas as pd
import mediapipe as mp
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk
import traceback

# ——— RESOURCE PATH FOR .EXE ———————————————————
def resource_path(rel_path):
    base = getattr(sys, '_MEIPASS', os.path.abspath("."))
    return os.path.join(base, rel_path)

# ——— CONFIG ——————————————————————————————————————
MODEL_PATH  = resource_path("rf_model.pkl")
DATA_DIR    = resource_path("data")
CAM_DEVICE  = 0
POPUP_DELAY = 1000

# Colors
COLOR_LIGHT_RED = "#FFCDD2"; COLOR_WHITE = "#FFFFFF"
COLOR_MAROON = "#8B0000"; COLOR_BG_START = "#FFEDED"; COLOR_BG_END = "#F8EDEF"

# ——— SAFE MODEL LOAD ———————————————————————————
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)
    model = None

available_folders = []
if os.path.exists(DATA_DIR):
    available_folders = [f for f in os.listdir(DATA_DIR) if f.isalpha() and len(f)==1]

# ——— MEDIA PIPELINE ————————————————————————————
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# ——— TKINTER GUI SETUP ————————————————————————
root = tk.Tk()
root.title("Sign Translator for DEAF & DUMB")
root.geometry("1000x650")

root_canvas = tk.Canvas(root, highlightthickness=0)
root_canvas.pack(fill="both", expand=True)

def draw_root_gradient(event=None):
    root_canvas.delete("bg")
    w, h = event.width, event.height
    for i in range(h):
        ratio = i / max(h-1, 1)
        r1,g1,b1 = root.winfo_rgb(COLOR_BG_START)
        r2,g2,b2 = root.winfo_rgb(COLOR_BG_END)
        r = int(r1 + (r2-r1)*ratio)>>8
        g = int(g1 + (g2-g1)*ratio)>>8
        b = int(b1 + (b2-b1)*ratio)>>8
        color = f"#{r:02x}{g:02x}{b:02x}"
        root_canvas.create_line(0, i, w, i, fill=color, tags="bg")
    root_canvas.tag_lower("bg")

root_canvas.bind("<Configure>", draw_root_gradient)
container = ttk.Frame(root_canvas)
root_canvas.create_window(0, 0, anchor="nw", window=container, tags="cont")

# ——— STYLES ———————————————————————————————————
style = ttk.Style()
style.configure("TEntry", font=("Segoe UI", 12), fieldbackground=COLOR_WHITE)
style.configure("TButton", font=("Segoe UI", 12, "bold"), foreground=COLOR_MAROON, background=COLOR_LIGHT_RED)
style.map("TButton", background=[("active", COLOR_MAROON)], foreground=[("active", COLOR_WHITE)])

# ——— BANNER ————————————————————————————————————
banner = tk.Canvas(container, height=50, highlightthickness=0)
banner.pack(fill="x")

def draw_banner(e=None):
    banner.delete("all")
    w = banner.winfo_width()
    for x in range(w):
        ratio = x/(w-1)
        r = int(255 - (255-139)*ratio)
        g = int(205 - (205-0)*ratio)
        b = int(210 - (210-0)*ratio)
        banner.create_line(x,0,x,50, fill=f"#{r:02x}{g:02x}{b:02x}")
    banner.create_text(w//2,25, text="ISL Translator", font=("Segoe UI", 20, "bold"), fill=COLOR_WHITE)

banner.bind("<Configure>", draw_banner)

# ——— MAIN PANES ————————————————————————————
main_pane = ttk.Frame(container)
main_pane.pack(fill="both", expand=True, padx=10, pady=10)

left_canvas = tk.Canvas(main_pane, width=250, highlightthickness=0, bd=1, relief="solid")
left_canvas.pack(side="left", fill="y", padx=(0,10))

right_frame = ttk.Frame(main_pane)
right_frame.pack(side="left", fill="both", expand=True)

video_label = tk.Label(right_frame, bd=1, relief="solid")
video_label.pack(fill="both", expand=True)

status = ttk.Label(container, text="Show gestures live. Type text below to Translate it", anchor="w", font=("Segoe UI",10))
status.pack(fill="x", padx=10)

entry_frame = ttk.Frame(container)
entry_frame.pack(fill="both", expand=True, pady=10, padx=10)
txt_var = tk.StringVar()

ttk.Label(entry_frame, text="Enter text:", font=("Segoe UI",12)).pack(side="left")
ttk.Entry(entry_frame, textvariable=txt_var, width=30).pack(side="left", padx=5, fill="x", expand=True)
ttk.Button(entry_frame, text="Show", command=lambda: threading.Thread(target=start_text_popups, daemon=True).start()).pack(side="left")

# ——— APP STATE ——————————————————————————————————
mode = "gesture"
popup_paths = []
popup_index = 0
last_label = ""

# ——— DRAW FUNCTIONS ————————————————————————
def draw_left_gradient(e=None):
    left_canvas.delete("grad")
    w,h = left_canvas.winfo_width(), left_canvas.winfo_height()
    for i in range(h):
        grey = int(255 - i/h * 5)
        left_canvas.create_line(0,i,w,i,fill=f"#{grey:02x}{grey:02x}{grey:02x}", tags="grad")
    draw_big_letter(last_label)

def draw_big_letter(txt):
    left_canvas.delete("letter")
    w,h = left_canvas.winfo_width(), left_canvas.winfo_height()
    left_canvas.create_text(w//2, h//2, text=txt, font=("Segoe UI",72,"bold"), fill=COLOR_MAROON, tags="letter")

left_canvas.bind("<Configure>", draw_left_gradient)

# ——— VIDEO CAPTURE —————————————————————————
cap = cv2.VideoCapture(CAM_DEVICE)

def update_gesture():
    global last_label
    if mode != "gesture": return

    ret, frame = cap.read()
    if not ret: return root.after(15, update_gesture)
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    pred = ""

    if res.multi_hand_landmarks and model:
        for lm in res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
        feats = []
        for i in range(2):
            if i < len(res.multi_hand_landmarks):
                pts = res.multi_hand_landmarks[i].landmark
                feats += [v for p in pts for v in (p.x,p.y,p.z)]
            else:
                feats += [0.0]*63
        try:
            df = pd.DataFrame([feats], columns=model.feature_names_in_)
            pred = model.predict(df)[0]
        except Exception as e:
            print("Prediction error:", e)

    last_label = pred
    draw_big_letter(pred)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    imgtk = ImageTk.PhotoImage(img)
    video_label.imgtk = imgtk
    video_label.config(image=imgtk)
    root.after(15, update_gesture)

def start_text_popups():
    global mode, popup_paths, popup_index
    text = txt_var.get().strip().upper()
    popup_paths = []
    for ch in text:
        if ch in available_folders:
            folder = os.path.join(DATA_DIR, ch)
            imgs = sorted([f for f in os.listdir(folder) if f.lower().endswith((".png",".jpg",".jpeg"))])
            if imgs: popup_paths.append(os.path.join(folder, imgs[0]))
    if not popup_paths: return
    mode = "popup"; popup_index = 0
    show_next_popup()

def show_next_popup():
    global popup_index, mode
    if popup_index < len(popup_paths):
        path = popup_paths[popup_index]
        img = Image.open(path).resize((640,480), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(img)
        video_label.imgtk = imgtk
        video_label.config(image=imgtk)
        popup_index += 1
        root.after(POPUP_DELAY, show_next_popup)
    else:
        txt_var.set("")
        mode = "gesture"
        update_gesture()

# ——— START LOOP ————————————————————————————
update_gesture()
root.mainloop()
cap.release()
cv2.destroyAllWindows()