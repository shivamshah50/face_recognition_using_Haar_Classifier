import cv2
import numpy as np

cap = cv2.VideoCapture(0)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Camera not detected or already in use!")
    exit()

face_cascade = cv2.CascadeClassifier('./haarcascade_frontalface_alt.xml')

skip = 0
face_data = []
dataset_path = "./face_dataset/"

file_name = input("Enter the Name of Person : ")

while True:
    ret,frame = cap.read()
    gray_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    if ret == False:
        continue


    print("check 1")
    # detecMultiScale(frame_name,scaling factor,k(no. of neighbour)
    faces = face_cascade.detectMultiScale(gray_frame,1.3,5)
    print("faces = ",faces)
    # if len(faces) == 0:
    #     continue
    k = 1
    # we basically sort the list on the basis of their size
    # like if face is bigger , so we put their data in first place and then second and so on.
    faces = sorted(faces,key = lambda x : x[2] * x[3],reverse = True)

    skip += 1
    print("check 2")
    for face in faces[:1]:
        x,y,w,h = face
        # offset -> mean padding
        offset = 5
        face_offset = frame[y-offset:y+h+offset,x-offset:x+w+offset]
        face_selection = cv2.resize(face_offset,(100,100))

        if skip%10 == 0:
            face_data.append(face_selection)
            print(len(face_data))

        cv2.imshow(str(k),face_selection)
        k+=1

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    print("check 3")

    cv2.imshow("Faces",frame)
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27: 
        # 'q' or ESC key
        break
    


face_data = np.array(face_data)
face_data = face_data.reshape((face_data.shape[0],-1))
print(face_data.shape)

np.save(dataset_path + file_name , face_data)
print("Dataset saved at : {}".format(dataset_path + file_name + ".npy"))

cap.release()
cv2.destroyAllWindows()

















