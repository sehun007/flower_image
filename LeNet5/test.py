"""
    test()函数
        *model_name: 测试的模型名称
        *model: 测试的模型
        *test_loader: 测试数据集
        *criterion: 损失函数

        return: 返回测试的loss、acc
"""
import torch.nn as nn
import torch
import matplotlib.pyplot as plt
from Alexnet_model import AlexNet
from LeNet_model import LeNet5
from ResNet_model import ResNet
from GoogleNet_model import GoogLeNet
from Vgg16_model import Vgg16
from Vgg19_model import Vgg19
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch.optim as optim
from torch.utils.data import dataset,DataLoader
from torchvision.datasets import ImageFolder

train_transform = transforms.Compose([
    transforms.Resize((227, 227)),
    transforms.RandomHorizontalFlip(),  # 水平翻转
    transforms.ToTensor(),  # 将数据转化为tensor张量的格式
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 对图片做归一化处理
])
val_transform = transforms.Compose(
    [transforms.Resize((227, 227)),
     transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
     ]
)
root_train = r'E:\GitLoadWareHouse\LeNet5\data\train'
root_val = r'E:\GitLoadWareHouse\LeNet5\data\val'
# ImageFolder假设所有的文件按文件夹保存好，每个文件夹下面存贮同一类别的图片，文件夹的名字为分类的名字
train_dataset = ImageFolder(root_train, transform=train_transform)
val_dataset = ImageFolder(root_val, transform=val_transform)
# print(train_dataset.classes) # 根据分的文件夹的名字来确定的类别，就是文件夹的名字，列表结构
# print(train_dataset.class_to_idx)  # 按顺序为这些类别定义索引为0,1...，字典结构
# print(len(train_dataset.imgs)) # 返回一个列表，每个列表包含一个集合(image_name, class_num)
train_dataloader = DataLoader(train_dataset, batch_size=10, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=10, shuffle=True)
def test(model_name, model, val_dataloader):
    '''
    :param model_name: 测试的模型名称
    :param model: 测试的模型
    :param val_dataloader: 测试数据集
    :return: 返回测试的loss、acc
    '''
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 损失函数
    loss_fun = nn.CrossEntropyLoss()

    test_parameter = torch.load(r"E:\GitLoadWareHouse\LeNet5\{}_best.pth".format(model_name))
    model.load_state_dict(test_parameter)

    test_loss = 0.0
    test_sample_num = 0
    test_accuracy_num = 0
    test_acc = 0.0

    # 测试步骤开始
    model.eval()
    with torch.no_grad():
        print("------------------{}测试开始---------------------".format(model_name))
        for batch,(data, label) in enumerate(val_dataloader):
            data, label = data.to(device), label.to(device)
            outputs = model(data)
            loss = loss_fun(outputs, label)
            test_loss += loss.item()

            outputs_ = outputs.argmax(1)
            test_accuracy_num += torch.sum(outputs_ == label)
            test_sample_num += label.size(0)
            # break

    test_acc = test_accuracy_num / test_sample_num
    print("{}测试结果 loss：{} —— acc：{}".format(model_name, test_loss, test_acc))
    return test_loss, test_acc

# 实例化模型开始训练
LeNet5 = LeNet5(5)
AlexNet = AlexNet(5)
GoogLeNet = GoogLeNet(5)
Vgg16 = Vgg16(5)
Vgg19 = Vgg19(5)
ResNet = ResNet()

# 存储测试数据的损失值和精确度
nets_test_loss = []
nets_test_acc = []

test_nets = [LeNet5, AlexNet,  Vgg16, Vgg19, ResNet]
test_nets_name = ['LeNet5', 'AlexNet',  'Vgg16', 'Vgg19', 'ResNet']

print('参数明细:epochs-->{}, optimizer-->{}, loss_fun-->{},lr-->{}, batch_size-->{}'.format(20, 'Adam','CrossEntropyLoss', 0.001, 10))
for i in range(len(test_nets)):
    test_loss, test_acc = test(test_nets_name[i], test_nets[i], val_dataloader)
    nets_test_loss.append(test_loss)
    nets_test_acc.append(test_acc)

def test_visualize(loss_data, acc_data, nets_name):
    plt.figure(figsize=(16, 5))
    plt.subplot(1,2,1)
    plt.bar(nets_name, loss_data)
    plt.title('test_loss', fontsize=20)
    plt.xlabel('model', fontsize=15)
    plt.ylabel('loss', fontsize=20)
    for a,b in zip(nets_name, loss_data):
        plt.text(a, b, '%.2f' %b, ha='center', fontsize=18)

    plt.subplot(1, 2, 1)
    plt.bar(nets_name, acc_data)
    plt.title('test_acc', fontsize=20)
    plt.xlabel('model', fontsize=15)
    plt.ylabel('loss', fontsize=20)
    for a, b in zip(nets_name, acc_data):
        plt.text(a, b, '%.2f' % b, ha='center', fontsize=18)
    plt.show()


nets_test_acc_ = []
for i in nets_test_acc:
    nets_test_acc_.append(i.cpu())

test_visualize(nets_test_loss, nets_test_acc_, test_nets_name)
