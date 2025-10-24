#测试本地图片
python demo/image_demo.py configs/pretrain/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.py pretrained/yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.pth PCAPD.jpg 'person','car','dog' --topk 100 --threshold 0.3 --output-dir ./res
