# 将数据集:./data/flowers进行分类，分为训练集train,验证集val
import os
import random
import shutil

def mkfile(file):  # 创建文件夹
    if not os.path.exists(file):
        os.makedirs(file)

# 创建训练集train文件夹，测试集val文件夹
mkfile(r'.\data\train')
mkfile(r'.\data\val')
file_path = r'D:\deeplearning\data\flower_photos'
print(os.listdir(file_path))
# 创建train,val文件夹，分别在两个文件夹下面创建['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']文件夹
for cal in os.listdir(file_path):
    mkfile(os.path.join(r'.\data\train', cal))
    mkfile(os.path.join(r'.\data\val', cal))
# 创建训练集和验证集的划分比例，训练集：验证集 = 9：1
split_rate = 0.1

for cal in os.listdir(file_path): # 遍历花雷文件夹的名称
    cal_path = os.path.join(file_path, cal)
    images = os.listdir(cal_path)  # 获取cal文件夹下的所有图片名称，返回列表
    # 从images列表中随机抽取k个图像的名称，保存为验证集的名称
    eval_name = random.sample(images, k=int(len(images) * split_rate))
    for index, image in enumerate(images):
        # 保存验证集Val
        if image in eval_name:
            image_path = cal_path + '/' + image
            target_path = r'D:/deeplearning/LeNet5/data/val/' + cal
            shutil.copy(image_path, target_path)
        else:
            image_path = cal_path + '/' + image
            target_path = r'D:/deeplearning/LeNet5/data/train/' + cal
            shutil.copy(image_path, target_path)
        print('[{}] processing {}/{}'.format(cal, index+1, len(images), end = ' '))




