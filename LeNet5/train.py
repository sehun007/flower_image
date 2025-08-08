# 导入包
import torch
import torchvision
import torch.nn as nn
import torchvision.transforms as transforms
import torch.optim as optim
from torch.utils.data import dataset,DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
from Alexnet_model import AlexNet
from LeNet_model import LeNet5
from ResNet_model import ResNet
from GoogleNet_model import GoogLeNet
from Vgg16_model import Vgg16
from Vgg19_model import Vgg19
import matplotlib.pyplot as plt
import PIL.Image as Image  # 将图片打开
import os

# 导入数据
# 对图片进行各种转换操作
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
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=True)

# 定义训练函数
'''
train() 训练函数
* model_name:需要训练模型的名称
* model：需要训练的模型
* train_loader: 训练数据集
* loss_fun:损失函数
* optimizer:优化器
* epoches:训练轮数
'''
def train(model_name, model, train_dataloader,optimizer='Adam', epochs=10):
    '''
    :param model_name: 模型的名字
    :param model: 模型实例化
    :param train_dataloader:训练数据
    :param loss_fun: 损失函数
    :param optimizer: 优化器
    :param epochs: 迭代次数
    :return:
    '''
    # 将模型放入gpu或cpu中
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # optimizer优化器
    if optimizer == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=0.01)
    elif optimizer == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.01)

    train_loss = []
    train_acc = []
    best_acc = 0
    print('---------------------{}------------------'.format(model_name))
    # 训练epoch次
    for epoch in range(epochs):
        epoch_loss = 0.0 # 记录每一轮的总损失
        epoch_accuracy_num = 0 # 记录每一轮正确预测的样本数
        epoch_sample_num = 0 # 记录每一轮的样本数
        step = 0 # 记录批次步骤
        # 训练步骤开始
        model.train()
        i = 0
        for batch, (data, label) in enumerate(train_dataloader): # 返回每一个batch的图片数据及标签
            # 数据放入device中
            image, label = data.to(device), label.to(device)
            # 梯度清零
            optimizer.zero_grad()  # 清空历史梯度
            # 模型训练
            outputs = model(image)
            # 损失值
            loss_fun = nn.CrossEntropyLoss()
            loss = loss_fun(outputs, label)
            # print(loss)
            # 记录每个batch_size总的损失值
            epoch_loss += loss.item()
            # 神经网络反向传播
            loss.backward()
            # 梯度更新
            optimizer.step()
            outputs_ = outputs.argmax(1)  # 输出转为最大概率的下标
            epoch_accuracy_num += torch.sum(label == outputs_) # 累加该批次争取预测的个数
            epoch_sample_num += label.size(0)
           # 反向传播
        epoch_acc = epoch_accuracy_num / epoch_sample_num
        train_loss.append(epoch_loss)
        train_acc.append(epoch_acc)
        flag = epoch + 1
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), r"E:\GitLoadWareHouse\LeNet5\{}_best.pth".format(model_name))
            print("第{}轮结果：训练集上：loss：{} —— acc：{}   new best!!!".format(flag, '%.5f' % epoch_loss,
                                                                               '%.5f' % epoch_acc))
        else:
            print("第{}轮结果：训练集上：loss：{} —— acc：{}".format(flag, '%.5f' % epoch_loss, '%.5f' % epoch_acc))

    torch.save(model.state_dict(), r"E:\GitLoadWareHouse\LeNet5\{}_last.pth".format(model_name))
    print("保存成功！！！")
    return train_acc, train_loss


# 实例化模型开始训练
LeNet5 = LeNet5(5)
AlexNet = AlexNet(5)
# GoogLeNet = GoogLeNet(5)
Vgg16 = Vgg16(5)
Vgg19 = Vgg19(5)
ResNet = ResNet(5)

train_nets = [LeNet5, AlexNet, Vgg16, Vgg19,GoogLeNet, ResNet]
train_nets_name = ['LeNet5', 'AlexNet',  'Vgg16', 'Vgg19','GoogLeNet','ResNet']
# train_loss, train_acc = train(model_name=train_nets_name[0], model=train_nets[0], train_dataloader=train_dataloader, loss_fun=nn.CrossEntropyLoss, optimizer='Adam', epochs=20)
# # 存储训练数据的损失和精确度
nets_train_loss = []
nets_train_acc = []
print('参数明细:epochs-->{}, optimizer-->{}, loss_fun-->{},lr-->{}, batch_size-->{}'.format(20, 'Adam','CrossEntropyLoss', 0.01, 10))
for i in range(len(train_nets)):
    train_loss, train_acc = train(model_name=train_nets_name[i], model=train_nets[i], train_dataloader=train_dataloader, optimizer='Adam', epochs=10)
    nets_train_loss.append(train_loss)
    nets_train_acc.append(train_acc)

# 解决中文显示问题
plt.rcParams['font.sans_serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

def train_visualize(loss_data, acc_data, nets_name):
    plt.figure(figsize=(16,5))
    plt.subplot(1,2,1)
    for loss in loss_data:
        plt.plot(range(20), loss)
        plt.title('Loss')
        plt.xlabel('epoches', fontsize=15)
        plt.ylabel('loss', fontsize=15)
    plt.legend(nets_name, fontsize=11)

    plt.subplot(1,2,2)
    for acc in acc_data:
        plt.plot(range(20), acc)
        plt.title('accuracy')
        plt.xlabel('epoches', fontsize=15)
        plt.ylabel('accuracy', fontsize=15)
    plt.legend(nets_name, fontsize=11)

nets_train_acc_ = []
for i in nets_train_acc:
    acc = []
    for j in i:
        acc.append(j.cpu())
    nets_train_acc_.append(acc)

train_visualize(nets_train_loss, nets_train_acc_, train_nets_name)







