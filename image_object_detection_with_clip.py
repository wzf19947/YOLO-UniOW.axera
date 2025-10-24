import cv2
from yoloworld import YOLOWorld, DetectionDrawer, TextEmbedder
import onnxruntime
import numpy as np

model_path = "work_dir/yolo_uniow_s.onnx"
# get class embeddings
text_embedder = TextEmbedder(device="cpu")
class_list = ['dog', 'horse', 'sheep', 'cow']
text_token = text_embedder.forward_tokenizer([class_list])
np.save("demo_text_token_onboard.npy",text_token.input_ids.cpu().numpy().astype(np.int32))
clip_path = "work_dir/clip_vit_b32.onnx"
clip_session = onnxruntime.InferenceSession(clip_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
outputs = clip_session.run(None, {'text_tokens': np.array(text_token.input_ids)})
class_embeddings = outputs[0]
# Initialize YOLO-World object detector
yoloworld_detector = YOLOWorld(model_path, conf_thres=0.25, iou_thres=0.45)

# Initialize DetectionDrawer
drawer = DetectionDrawer(np.array(class_list))

img_url = "./ssd_horse.jpg"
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
cv2.imwrite("./onnx_result_with_clip.png", combined_img)