############################# reading MIL datasets for UNI feature extraction ##############################
import natsort
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import torch
import numpy as np


class Read_MIL_Datasets_UNI(Dataset):
    """
    Read patch bags for the original MahmoodLab UNI encoder.

    Key differences from the original Read_MIL_Datasets.py:
    1. Uses UNI/ImageNet normalization:
       mean=(0.485, 0.456, 0.406)
       std =(0.229, 0.224, 0.225)
    2. Converts every patch explicitly to RGB.
    3. Uses Resize(224) + CenterCrop(224), matching the official UNI transform.
    4. Fixes the >bags_len center-selection off-by-one issue.
    """

    def __init__(self, read_path=None, img_size=224, bags_len=5000):
        super().__init__()
        self.read_path = read_path
        self.img_size = int(img_size)
        self.bags_len = bags_len

        self.transform_rgb = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

        self.bags_img_path, self.bags_label_path = self.form_bags()

    @staticmethod
    def _default_loader(path):
        return Image.open(path).convert("RGB")

    def form_bags(self):
        bags_img_list_inter = []
        class_path = natsort.natsorted(
            os.listdir(self.read_path), alg=natsort.ns.PATH
        )

        for class_files_name in class_path:
            class_dir = os.path.join(self.read_path, class_files_name)
            bags_name_list = natsort.natsorted(
                os.listdir(class_dir), alg=natsort.ns.PATH
            )
            bags_img_list_inter.append(
                [os.path.join(class_dir, bags_name) for bags_name in bags_name_list]
            )

        bag_label_npa = np.zeros((1))
        for label_num, label_search in enumerate(bags_img_list_inter):
            bag_label_npa = np.concatenate(
                (bag_label_npa, np.zeros(len(label_search)) + label_num)
            )

        bag_img_list = []
        for class_bags in bags_img_list_inter:
            bag_img_list += class_bags

        return bag_img_list, bag_label_npa[1:]

    def __getitem__(self, item):
        bags_label_arr = self.bags_label_path[item]
        bags_label_tensor = torch.tensor(bags_label_arr, dtype=torch.long)
        bags_img_batch_path = self.bags_img_path[item]

        bags_img_name_list = natsort.natsorted(
            os.listdir(bags_img_batch_path), alg=natsort.ns.PATH
        )

        # Keep exactly bags_len central patches when the bag is too large.
        if len(bags_img_name_list) > self.bags_len:
            start = (len(bags_img_name_list) - self.bags_len) // 2
            selected_names = bags_img_name_list[start:start + self.bags_len]
        else:
            selected_names = bags_img_name_list

        img_word_sum = torch.zeros(
            (len(selected_names), 3, self.img_size, self.img_size),
            dtype=torch.float32,
        )

        for img_ord, x_name in enumerate(selected_names):
            img_path = os.path.join(bags_img_batch_path, x_name)
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                img_word_sum[img_ord] = self.transform_rgb(img)

        return img_word_sum, bags_label_tensor

    def __len__(self):
        return len(self.bags_img_path)


if __name__ == "__main__":
    read_path = r"/path/to/your/MIL_IMG/Train"
    dataset = Read_MIL_Datasets_UNI(
        read_path=read_path,
        img_size=224,
        bags_len=5000,
    )

    loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
    )

    for img_bag, label in loader:
        print("bag shape:", img_bag.shape)
        print("label:", label)
        break
