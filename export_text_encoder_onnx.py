import os
import sys
import warnings
from io import BytesIO
import numpy as np
import onnx
import torch
from mmdet.apis import init_detector
from mmengine.logging import print_log
from mmengine.utils.path import mkdir_or_exist

# Add MMYOLO ROOT to sys.path
sys.path.append(os.getcwd())
from projects.easydeploy.model import DeployModel, MMYOLOBackend  # noqa E402

warnings.filterwarnings(action='ignore', category=torch.jit.TracerWarning)
warnings.filterwarnings(action='ignore', category=torch.jit.ScriptWarning)
warnings.filterwarnings(action='ignore', category=UserWarning)
warnings.filterwarnings(action='ignore', category=FutureWarning)
warnings.filterwarnings(action='ignore', category=ResourceWarning)


def build_model_from_cfg(config_path, checkpoint_path, device):
    model = init_detector(config_path, checkpoint_path, device=device)
    model.eval()
    return model

def main():
    work_dir = 'work_dir'
    mkdir_or_exist(work_dir)
    backend = MMYOLOBackend('onnxruntime')
    config     = 'configs/pretrain/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.py'
    checkpoint = 'pretrained/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.pth'
    baseModel = build_model_from_cfg(config, checkpoint,'cpu')
    texts = ['dog', 'horse', 'sheep', 'cow']
    # reparameterize text into YOLO-World
    if hasattr(baseModel, 'reparameterize'):
        print('text:',texts)
        baseModel.reparameterize([texts])
    deploy_model = DeployModel(
        baseModel=baseModel, backend=backend, postprocess_cfg=None)
    deploy_model.eval()
    
    txt_model = deploy_model.baseModel.backbone.text_model
    tokens = txt_model.forward_tokenizer([texts])
    # dry run
    txt_feats = txt_model(tokens)
    txt_feats = txt_feats.detach().cpu().numpy().astype(np.float32)
    np.savez("dog.npz", class_embeddings=txt_feats, class_list=np.array(texts))
    save_onnx_path = os.path.join(work_dir, 'clip_vit_b32.onnx')
    print('save onnx to:', save_onnx_path)
    with torch.no_grad():
        # export onnx
        with BytesIO() as f:
            torch.onnx.export(
                txt_model,
                tokens.input_ids,
                f,
                input_names=['text_tokens'],
                output_names=['text_features'],
                opset_version=11)
            f.seek(0)
            onnx_model = onnx.load(f)
            onnx.checker.check_model(onnx_model)

        try:
            import onnxsim
            onnx_model, check = onnxsim.simplify(onnx_model)
            assert check, 'assert check failed'
        except Exception as e:
            print_log(f'Simplify failure: {e}')
        onnx.save(onnx_model, save_onnx_path)
        print_log(f'ONNX export success, save into {save_onnx_path}')

    coco_names = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"]
    

    os.makedirs("tokens", exist_ok=True)

    coco_names_group4 = [coco_names[i:i+4] for i in range(0, len(coco_names), 4)]

    for class_name_ in coco_names_group4:
        print(f"Saving {class_name_}")
        class_name = class_name_[0]
        tokens = txt_model.forward_tokenizer([class_name_])
        print('tokens:',tokens.input_ids.shape)
        tokens = tokens.input_ids.cpu().numpy()
        np.save(f"tokens/{class_name.replace(' ', '_')}.npy", tokens)

    os.system("tar -cvf work_dir/yolo_world_calib_token_data.tar tokens/*.npy")
if __name__ == '__main__':
    main()
