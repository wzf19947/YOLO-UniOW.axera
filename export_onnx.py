import os
import sys
import warnings
from io import BytesIO
import json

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
    
    device = 'cpu'
    work_dir = 'work_dir'
    mkdir_or_exist(work_dir)
    backend = MMYOLOBackend('onnxruntime')
    config     = 'configs/pretrain/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.py'
    checkpoint = 'pretrained/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.pth'
    baseModel = build_model_from_cfg(config, checkpoint,device)

    custom_text = 'data/texts/coco_class_texts.json'
    with open(custom_text) as f:
        texts = json.load(f)
    texts = [x[0] for x in texts]
    # reparameterize text into YOLO-World
    if hasattr(baseModel, 'reparameterize'):
        print('text:',texts)
        baseModel.reparameterize([texts])
    deploy_model = DeployModel(
        baseModel=baseModel, backend=backend, postprocess_cfg=None)
    deploy_model.eval()
    fake_input = torch.randn(1, 3, 640, 640).to(device)
    txt_feats = torch.randn(1, 4, 512, requires_grad=False).to(device)
    # dry run
    deploy_model(fake_input,txt_feats)
    save_onnx_path = os.path.join(work_dir, 'yolo_uniow_s.onnx')
    print('save onnx to:', save_onnx_path)
    with torch.no_grad():
        # export onnx
        with BytesIO() as f:
            torch.onnx.export(
                deploy_model.eval(),
                (fake_input,txt_feats),
                f,
                input_names=['images','text_features'],
                output_names=None,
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


if __name__ == '__main__':
    main()
