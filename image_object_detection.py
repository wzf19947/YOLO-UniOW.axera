import cv2
from yoloworld import YOLOWorld, DetectionDrawer, read_class_embeddings

model_path = "work_dir/yolo_uniow_s.onnx"
embed_path = "embeddings/dog.npz"

# Load class embeddings
class_embeddings, class_list = read_class_embeddings(embed_path)
print("Detecting classes:", class_list)

# Initialize YOLO-World object detector
yoloworld_detector = YOLOWorld(model_path, conf_thres=0.25, iou_thres=0.45)

# Initialize DetectionDrawer
drawer = DetectionDrawer(class_list)

img_url = "ssd_horse.jpg"
img = cv2.imread(img_url)

# Detect Objects
boxes, scores, class_ids = yoloworld_detector(img, class_embeddings)
print(f"num of boxes:{len(scores)}")

# Draw detections
combined_img = drawer(img, boxes, scores, class_ids)

'''
cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
cv2.imshow("Output", combined_img)
cv2.waitKey(0)
'''
cv2.imwrite("onnx_result.png", combined_img)
