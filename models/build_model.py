import models
import torch


def build_model(opt):
    """
    模型构建器（工厂函数）的最终版。
    能为VMUNet, Mamba_Unet, 和其他模型进行正确的实例化和初始化。
    """
    model_opt = opt.copy()
    model_type = model_opt.pop('model_type')
    model_class = models.__dict__[model_type]

    if model_type == 'MambaUnet':
        # 模拟MambaUnet期望的config对象
        class MockConfig:
            def __init__(self, opt):
                self.MODEL = type('model', (), {})()
                self.MODEL.VSSM = type('vssm', (), {})()
                self.MODEL.SWIN = type('swin', (), {})()
                self.TRAIN = type('train', (), {})()

                self.MODEL.VSSM.PATCH_SIZE = opt.get('patch_size', 4)
                self.MODEL.VSSM.IN_CHANS = opt.get('in_channels')
                self.MODEL.VSSM.EMBED_DIM = opt.get('embed_dim', 96)
                self.MODEL.VSSM.DEPTHS = opt.get('depths')
                self.MODEL.VSSM.SCAN_MODE = opt.get('scan_mode', '4dir')
                self.MODEL.SWIN.MLP_RATIO = opt.get('mlp_ratio', 4.0)
                self.MODEL.DROP_RATE = opt.get('drop_rate', 0.0)
                self.MODEL.DROP_PATH_RATE = opt.get('drop_path_rate', 0.1)
                self.MODEL.SWIN.PATCH_NORM = opt.get('patch_norm', True)
                self.TRAIN.USE_CHECKPOINT = opt.get('use_checkpoint', False)
                self.MODEL.PRETRAIN_CKPT = opt.get('load_ckpt_path')

        config = MockConfig(model_opt)

        model = model_class(
            config=config,
            img_size=model_opt.get('img_size', 256),
            num_classes=model_opt.get('out_channels')
        )
        model.load_from(config)

    else:
        # 对于所有其他（原始的）模型
        print(f"Building model of type: {model_type}")

        model = model_class(**model_opt)

        print(f"Initializing {model_type} using generic 'init_weights()' method...")
        if hasattr(model, 'init_weights'):
            model.init_weights(**model_opt)

    # --- 后续处理逻辑 ---
    if opt.get('test_mode', False):
        model.eval()

    return model
