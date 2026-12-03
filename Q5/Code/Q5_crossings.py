import cv2, csv, os, sys

# VIDEO = "families"
VIDEO = "individuals"
LINE = ((650, 138), (646, 540))   # still a placeholder: see below

here = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(here, VIDEO + ".mp4")
cap = cv2.VideoCapture(path)
if not cap.isOpened():
    sys.exit("Could not open the video.")

fps = cap.get(cv2.CAP_PROP_FPS)
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"fps = {fps}, frames = {n_frames}")

records = []          # (frame, time_s, x, y)
frame_idx = 0
mouse = [0, 0]
group = 1

def on_mouse(event, x, y, flags, param):
    mouse[0], mouse[1] = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        records.append((frame_idx, frame_idx / fps, x, y, group))
        print(f"logged frame {frame_idx}, t = {frame_idx / fps:.1f} s, group {group}")

cv2.namedWindow("video")
cv2.setMouseCallback("video", on_mouse)

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ok, base = cap.read()
loaded_idx = frame_idx

while True:
    if frame_idx != loaded_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, base = cap.read()
        loaded_idx = frame_idx
        if not ok:
            break

    frame = base.copy()
    cv2.line(frame, LINE[0], LINE[1], (0, 255, 255), 1)
    for r in records:
        col = (0, 0, 255) if r[0] == frame_idx else (255, 0, 0)
        cv2.circle(frame, (r[2], r[3]), 4, col, -1)
    cv2.putText(frame, f"frame {frame_idx}  t={frame_idx / fps:.1f}s",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"group {group}   next person #{len(records) + 1}   logged {len(records)}",
                (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("video", frame)

    key = cv2.waitKey(20) & 0xFF          # returns after 20 ms, so the window keeps redrawing
    if key == 255:                         # no key pressed
        continue
    if key == ord("d"):   frame_idx = min(frame_idx + 1, n_frames - 1)
    elif key == ord("a"): frame_idx = max(frame_idx - 1, 0)
    elif key == ord("f"): frame_idx = min(frame_idx + 10, n_frames - 1)
    elif key == ord("s"): frame_idx = max(frame_idx - 10, 0)
    elif key == ord("]"): group += 1
    elif key == ord("["): group = max(group - 1, 0)
    elif key == ord("u") and records: records.pop()
    elif key == ord("q"): break

cap.release()
cv2.destroyAllWindows()

records.sort(key=lambda r: r[0])
with open(os.path.join(here, VIDEO + ".csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["person", "frame", "time_s", "x", "y", "group"])
    for i, r in enumerate(records, 1):
        w.writerow([i, *r])

times = [r[1] for r in records]
print([round(t2 - t1, 1) for t1, t2 in zip(times, times[1:])])