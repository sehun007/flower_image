import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义Lenet5模型
'''LeNet5模型代码'''


class LeNet5(nn.Module):
    def __init__(self, num_classes, times=7):
        super(LeNet5, self).__init__()
        self.convnet = nn.Sequential(
            # 输入大小为3*32*32，输出大小为28*28，输入通道为1，输出为6，卷积核为5
            nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5),
            nn.BatchNorm2d(6),
            # 使用ReLU激活函数
            nn.ReLU(inplace=True),

            # 使用平均池化层
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5),
            nn.BatchNorm2d(120),
            nn.ReLU(inplace=True),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(120 * (8 * (times - 1) + 1) * (8 * (times - 1) + 1), 256),  # ***因为要修改输入图像的尺寸***
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    # 定义网络的前向运算
    def forward(self, img):
        output = self.convnet(img)
        #         print(output.shape)  # 查看尺寸大小
        # 在第一个全连接层与卷积层连接的位置
        # 需要将特征图拉成一个一维向量
        output = output.view(img.size(0), -1)
        output = self.fc(output)
        return output


if __name__ == "__main__":
    inputs = torch.ones((1, 3, 224, 224))
    net = LeNet5(5)
    output = net(inputs)
    print(output, inputs.shape)
