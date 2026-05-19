"""
训练/验证数据加载
"""
import os
import glob
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

 # 训练集，浑浊图A+清晰图B --> model
class GetTrainingPairs(Dataset):
    """ Common data pipeline to organize and generate
         training pairs for various datasets   
    """
    def __init__(self, root, dataset_name, transforms_=None):
        self.transform = transforms.Compose(transforms_)
        # 输入图像A，目标图像B
        self.filesA, self.filesB = self.get_file_paths(root, dataset_name)
        # 数据长度取较短，防止数量不匹配报错
        self.len = min(len(self.filesA), len(self.filesB))

    def __getitem__(self, index):
        # A水下图，B清晰图
        img_A = Image.open(self.filesA[index % self.len])
        img_B = Image.open(self.filesB[index % self.len])

        # 数据增强，随机水平翻转（50%）
        # 提高泛化能力，防止过拟合
        if np.random.random() < 0.5:
            # ::-1表示水平翻转
            img_A = Image.fromarray(np.array(img_A)[:, ::-1, :], "RGB")
            img_B = Image.fromarray(np.array(img_B)[:, ::-1, :], "RGB")

        # 图像预处理
        img_A = self.transform(img_A)
        img_B = self.transform(img_B)
        # 返回字典数据
        return {"A": img_A, "B": img_B}

    def __len__(self):
        return self.len

    def get_file_paths(self, root, dataset_name):
        """
            根据不同数据集（EUVP / UFO-120）
            自动获取所有图片路径，配对A和B
        """
        if dataset_name=='EUVP':
            # EUVP数据集包含3个子文件夹
            filesA, filesB = [], []
            sub_dirs = ['underwater_imagenet', 'underwater_dark', 'underwater_scenes']
            # 遍历子目录，收集trainA（输入）和trainB（标签）
            for sd in sub_dirs:
                filesA += sorted(glob.glob(os.path.join(root, sd, 'trainA') + "/*.*"))
                filesB += sorted(glob.glob(os.path.join(root, sd, 'trainB') + "/*.*"))
        elif dataset_name=='UFO-120':
            # UFO-120数据集结构:lrd=低质图,hr=高清图
                filesA = sorted(glob.glob(os.path.join(root, 'lrd') + "/*.*"))
                filesB = sorted(glob.glob(os.path.join(root, 'hr') + "/*.*"))
        elif dataset_name=='UIEB':
            filesA = sorted(glob.glob(os.path.join(root, 'input') + "/*.*"))
            filesB = sorted(glob.glob(os.path.join(root, 'GT') + "/*.*"))
        elif dataset_name=='uw_data':
            filesA = sorted(glob.glob(os.path.join(root, 'train', 'a') + "/*.*"))
            filesB = sorted(glob.glob(os.path.join(root, 'train', 'b') + "/*.*"))
        elif dataset_name=='EUVP-200':
            filesA = sorted(glob.glob(os.path.join(root, 'raw-1985') + "/*.*"))
            filesB = sorted(glob.glob(os.path.join(root, 'ref-1985') + "/*.*"))
        elif dataset_name=='UIEB-100':
            filesA = sorted(glob.glob(os.path.join(root, 'raw-790') + "/*.*"))
            filesB = sorted(glob.glob(os.path.join(root, 'ref-790') + "/*.*"))
        return filesA, filesB


# 验证集加载
class GetValImage(Dataset):
    """ Common data pipeline to organize and generate
         vaditaion samples for various datasets   
    """
    def __init__(self, root, dataset_name, transforms_=None, sub_dir='validation'):
        self.transform = transforms.Compose(transforms_)
        self.files = self.get_file_paths(root, dataset_name)
        self.len = len(self.files)

    def __getitem__(self, index):
        img_val = Image.open(self.files[index % self.len])
        img_val = self.transform(img_val)
        return {"val": img_val}

    def __len__(self):
        return self.len

    def get_file_paths(self, root, dataset_name):
        if dataset_name=='EUVP':
            files = []
            sub_dirs = ['underwater_imagenet', 'underwater_dark', 'underwater_scenes']
            for sd in sub_dirs:
                files += sorted(glob.glob(os.path.join(root, sd, 'validation') + "/*.*"))
        elif dataset_name=='UFO-120':
            files = sorted(glob.glob(os.path.join(root, 'lrd') + "/*.*"))
        elif dataset_name=='UIEB':
            files = sorted(glob.glob(os.path.join(root, 'input') + "/*.*"))
        elif dataset_name=='uw_data':
            files = sorted(glob.glob(os.path.join(root, 'test', 'a') + "/*.*"))
        elif dataset_name=='EUVP-200':
            files = sorted(glob.glob(os.path.join(root, 'raw-200') + "/*.*"))
        elif dataset_name=='UIEB-100':
            files = sorted(glob.glob(os.path.join(root, 'raw-100') + "/*.*"))
        return files

