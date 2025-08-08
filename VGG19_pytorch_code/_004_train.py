import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn as nn

import torch.optim as optim
from tqdm import tqdm

from _002_MyDataset import MyDataSet
from _001_split_data import get_train_and_val
from _003_model import VGG19
import matplotlib.pyplot as plt
import time

t1 = time.time()

# 1. 读取train.txt和val.txt文件中的图片路径和对应标签，并绘制柱状图
train_data = r'train.txt'
val_data = r'val.txt'
train_img_path, train_labels, val_img_path, val_labels, classes = get_train_and_val(train_data, val_data)

# 2. 数据预处理格式
data_transform = {      # 数据预处理。 方法：随机裁剪，随机反转
        "train": transforms.Compose([transforms.RandomResizedCrop(227),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.ToTensor(),
                                     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]),
        "val": transforms.Compose([transforms.Resize((227, 227)),  # cannot 224, must (224, 224)
                                   transforms.ToTensor(),
                                   transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])}

# 3. 实例化训练集和验证集
train_dataset = MyDataSet(images_path=train_img_path,
                          images_class=train_labels,
                          transform=data_transform["train"])

val_dataset = MyDataSet(images_path=val_img_path,
                        images_class=val_labels,
                        transform=data_transform["val"])

# 4. 加载训练集和验证集
batch_size = 8      # 每次抓取图片的数量
num_classes = 5     # 类别数量
num_workers = 0     # 并行处理器数量，默认0

train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=num_workers)

val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=batch_size,
                                             shuffle=True,
                                             pin_memory=True,
                                             num_workers=num_workers)
t2 = time.time()

print(f"using {len(train_dataset)} images for training, {len(val_dataset)} images for validation.")
print(f'Loading images using time is {round((t2 - t1), 4)}s')

# 生成网络实例

model = VGG19(num_classes=num_classes)   # 初始化网络实例
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")     # 判断显卡设备

print(f"using {device} device.")
model.to(device=device)     # 将模型载入cpu或gpu
t3 = time.time()
print(f'Loading model using time is {round((t3 - t2), 4)}s')

# 定义损失函数
loss_function = nn.CrossEntropyLoss()

# 定义优化器
# print(f'model.parameters: {list(model.parameters())}')
optimizer = optim.Adam(model.parameters(), lr=0.01)

epochs = 20    # 训练总轮次
model_save_path = r'VGG19.pth'
best_acc = 0.0

train_steps = len(train_loader)
val_num = len(val_labels)
# print(train_steps)
train_loss = []
val_accuracy = []
t4 = time.time()
for epoch in range(epochs):
    # 训练过程
    model.train()
    running_loss = 0.0
    train_bar = tqdm(train_loader)      # 定义训练进度条，并保存数据集
    for step, data in enumerate(train_bar):  # 遍历数据集
        images, labels = data

        labels = torch.tensor(labels)
        optimizer.zero_grad()
        outputs = model(images.to(device))    # 将训练图像运行到训练设备
        loss = loss_function(outputs, labels.to(device))
        loss.backward()
        optimizer.step()

        # 打印训练信息
        running_loss += loss.item()
        train_bar.desc = f'train epoch[{epoch}/{epochs} loss:{round(float(loss), 3)}]'
    t5 = time.time()
    # 验证过程
    model.eval()
    acc = 0.0
    with torch.no_grad():   # 梯度清零
        val_bar = tqdm(val_loader)
        for data in val_bar:
            val_images, val_labels = data
            outputs = model(val_images.to(device))
            predict = torch.max(outputs, dim=1)[1]
            # print(predict)
            acc += torch.eq(predict, val_labels.to(device)).sum().item()

        val_acc = round((acc / val_num)*100, 4)     # 百分率
        print(f'[epoch {epoch+1}] train_loss:{round((running_loss/train_steps), 3)}  val_accuracy:{val_acc}%')
        train_loss.append(round((running_loss/train_steps), 3))
        val_accuracy.append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
    t = time.time()
    print(f'[epoch{epoch+1}] train_time:{t4 - t3},val:{t5 - t4}')
t5 = time.time()
with open('train and val trained dataset.txt','w+') as f:
    f.write('train loss:')
    for i in train_loss:
        f.write(f'{i}\t')
    f.write('\n')
    f.write('val accuracy')
    for j in val_accuracy:
        f.write(f'{j}\t')
    f.close()
print('Finished Training.')
plt.figure()
plt.title('VGG19 Train loss and Val accuracy')
plt.xlabel('epochs')
plt.ylabel('loss or accuracy')
plt.plot(range(epochs), train_loss, color='g', label='Train Loss')
plt.plot(range(epochs), val_accuracy, color='r', label='Val Accuracy')
plt.legend()
plt.savefig(fname='resnet.png')
plt.show()