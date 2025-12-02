import cv2
import numpy as np

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
filter_img = cv2.imread('batman.png', cv2.IMREAD_UNCHANGED)


filterON = True

while cap:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1) #flip vid
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)

    lower_red_1 = np.array([0,120,70])
    upper_red_1 = np.array([10, 255, 255])
    lower_red2 = np.array([170,120, 70])
    upper_red2 = np.array([180, 255, 255])         
    mask_red = cv2.inRange(hsv,lower_red_1, upper_red_1) +cv2.inRange(hsv,lower_red2,upper_red2)
    lower_green = np.array([40, 70, 70])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    RedPixels = cv2.countNonZero(mask_red)
    GreenPixels = cv2.countNonZero(mask_green)

    #filter off if detect red. on if green
    if RedPixels > 10000:
        filterON = False
    if GreenPixels > 10000:
        filterON = True

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
    if filterON == True:
        for (x,y,w,h) in faces:
            fw = int(w*1.5)
            fh =int(h * 1.5)
            resized = cv2.resize(filter_img, (int(fw), int(fh)))
            fx = int((x + w//2) - (fw//2))
            fy = int((y + h//2) - fh//2)
            fx2 = int(fx +  fw)
            fy2 = int(fy + fh)

            #skip frame  if out of bound
            if fx < 0 or fy < 0 or fx2 > frame.shape[1] or fy2 > frame.shape[0]:
                continue
            if len(resized.shape) == 3 and resized.shape[2] == 4:
                overlay = resized[:, :, :3]
                alpha = resized[:, :, 3]/ 255
                roi = frame[fy:fy2, fx:fx2]

                for c in range(3):
                    roi[:,:,c] = (alpha*overlay[:, :, c]) + ((1 - alpha) * roi[:, :, c])

                frame[fy:fy2, fx:fx2] =roi

    if filterON == True:
        status = "ON"
        color = (0,255,0)
    else:
        status = "OFF"
        color = (0,0,255)
    cv2.putText(frame, f"FILTER {status}", (30, 70),cv2.FONT_HERSHEY_SIMPLEX,2, color, 5)

    cv2.imshow("video", frame)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
