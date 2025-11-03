import cv2
import mediapipe as mp

# ۱️⃣ ماژول‌های Mediapipe
mp_face = mp.solutions.face_mesh          # ماژول مدل Face Mesh
mp_drawing = mp.solutions.drawing_utils   # ابزار رسم نقاط و خطوط

# ۲️⃣ فعال‌کردن دوربین
cap = cv2.VideoCapture(0)

# ۳️⃣ تنظیم و اجرای مدل MediaPipe FaceMesh
with mp_face.FaceMesh(
    max_num_faces=1,              # حداکثر تعداد چهره‌هایی که تشخیص می‌دهد
    refine_landmarks=True,        # نقاط دقیق‌تر مثل چشم‌ها و لب‌ها
    min_detection_confidence=0.5, # اطمینان برای تشخیص اولیه چهره
    min_tracking_confidence=0.5   # اطمینان برای دنبال کردن چهره در فریم‌های بعدی
) as face_mesh:

    while cap.isOpened():  # تا زمانی که دوربین باز است
        ret, frame = cap.read()   # خواندن هر فریم از دوربین
        if not ret:
            break  # اگر فریمی خوانده نشد، خروج از حلقه

        # ۴️⃣ برعکس کردن تصویر برای حالت آینه‌ای (اختیاری)
        frame = cv2.flip(frame, 1)

        # ۵️⃣ تبدیل رنگ‌ها از BGR به RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ۶️⃣ پردازش تصویر با مدل FaceMesh
        result = face_mesh.process(rgb_frame)

        # ۷️⃣ رسم نقاط و خطوط چهره
        if result.multi_face_landmarks:  # اگر چهره‌ای شناسایی شد
            for face_landmarks in result.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face.FACEMESH_TESSELATION,  # اتصالات بین نقاط
                    landmark_drawing_spec=None,   # None یعنی پیش‌فرض
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(0,255,0), thickness=1, circle_radius=1
                    )
                )

        # ۸️⃣ نمایش تصویر در پنجره
        cv2.imshow('MediaPipe FaceMesh', frame)

        # ۹️⃣ اگر دکمه ESC فشار داده شد، از حلقه خارج شو
        if cv2.waitKey(1) & 0xFF == 27:
            break

# 🔟 بستن همه منابع
cap.release()
cv2.destroyAllWindows()
