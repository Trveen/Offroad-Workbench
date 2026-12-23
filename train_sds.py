"""Use the IPC2 FastGS + SDS-GS trainer with smoothed, real heatmaps."""
from train_fastgs import main
from workbench_config import SDS_REPO


def configure_camera():
    from torch.nn.functional import interpolate
    from torchvision.transforms.functional import gaussian_blur
    from utils import camera_utils

    class SmoothedCamera(camera_utils.Camera):
        def __init__(self, *args, heatmap_tensor=None, **kwargs):
            if heatmap_tensor is None:
                raise ValueError(f"Missing SDS-GS heatmap for {kwargs['image_name']}")
            super().__init__(*args, **kwargs)
            heatmap = interpolate(heatmap_tensor.unsqueeze(0), size=(self.image_height, self.image_width),
                                  mode="bilinear", align_corners=False).squeeze(0)
            self.heatmap_mask = gaussian_blur(heatmap, kernel_size=[15, 15]).to(self.data_device) * 0.9 + 0.1

    camera_utils.Camera = SmoothedCamera


if __name__ == "__main__":
    main(SDS_REPO, "FastGS + SDS-GS", configure_camera, SDS_REPO / "train_time.py")
