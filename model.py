
import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义leaky_relu的快捷函数
def leaky_relu(x):
    return F.leaky_relu(x, negative_slope=0.1)

class LocalizationCNN(nn.Module):
    def __init__(self, num_antennas=8, num_samples=1024):
        """
        优化CNN定位模型 - 使用LeakyReLU
        """
        super(LocalizationCNN, self).__init__()
        
        self.num_antennas = num_antennas
        self.num_samples = num_samples
        
        self.conv1 = nn.Conv2d(2, 64, kernel_size=(3, 7), padding=(1, 3))
        self.bn1 = nn.BatchNorm2d(64)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(3, 5), padding=(1, 2))
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d((1, 4))
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=(3, 3), padding=(1, 1))
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d((1, 4))
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=(3, 3), padding=(1, 1))
        self.bn4 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d((2, 2))
        
        self.conv5 = nn.Conv2d(512, 512, kernel_size=(3, 3), padding=(1, 1))
        self.bn5 = nn.BatchNorm2d(512)
        
        self._initialize_fc_layers()
        
        self.fc1 = nn.Linear(self.flatten_size, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(256, 3)
        
    def _initialize_fc_layers(self):
        with torch.no_grad():
            x = torch.randn(1, 2, self.num_antennas, self.num_samples)
            x = leaky_relu(self.bn1(self.conv1(x)))
            x = leaky_relu(self.bn2(self.conv2(x)))
            x = self.pool2(x)
            x = leaky_relu(self.bn3(self.conv3(x)))
            x = self.pool3(x)
            x = leaky_relu(self.bn4(self.conv4(x)))
            x = self.pool4(x)
            x = leaky_relu(self.bn5(self.conv5(x)))
            self.flatten_size = x.numel()
    
    def forward(self, x):
        x = leaky_relu(self.bn1(self.conv1(x)))
        x = leaky_relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = leaky_relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = leaky_relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        x = leaky_relu(self.bn5(self.conv5(x)))
        
        x = x.view(x.size(0), -1)
        
        x = leaky_relu(self.fc1(x))
        x = self.dropout1(x)
        x = leaky_relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x

class SEBlock(nn.Module):
    """Squeeze-and-Excitation注意力模块"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class LocalizationResNet(nn.Module):
    def __init__(self, num_antennas=8, num_samples=1024):
        """
        优化的ResNet定位模型 - 添加SE注意力机制
        """
        super(LocalizationResNet, self).__init__()
        
        self.num_antennas = num_antennas
        self.num_samples = num_samples
        
        # 更宽的初始卷积层
        self.conv1 = nn.Conv2d(2, 64, kernel_size=(3, 7), stride=(1, 1), padding=(1, 3))
        self.bn1 = nn.BatchNorm2d(64)
        self.se1 = SEBlock(64)
        
        self.layer1 = self._make_layer(64, 64, 3)  # 增加层数
        self.layer2 = self._make_layer(64, 128, 3, stride=(1, 2))
        self.layer3 = self._make_layer(128, 256, 3, stride=(1, 2))
        self.layer4 = self._make_layer(256, 512, 2, stride=(1, 2))  # 增加一层
        
        self._initialize_fc_layers()
        
        # 更深的全连接层
        self.fc1 = nn.Linear(self.flatten_size, 1024)
        self.bn_fc1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(1024, 512)
        self.bn_fc2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(512, 256)
        self.bn_fc3 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(0.2)
        self.fc4 = nn.Linear(256, 3)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=(1, 1)):
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride))
        for _ in range(num_blocks - 1):
            layers.append(BasicBlock(out_channels, out_channels))
        layers.append(SEBlock(out_channels))  # 在每层后添加SE注意力
        return nn.Sequential(*layers)
    
    def _initialize_fc_layers(self):
        with torch.no_grad():
            x = torch.randn(1, 2, self.num_antennas, self.num_samples)
            x = leaky_relu(self.bn1(self.conv1(x)))
            x = self.se1(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = F.adaptive_avg_pool2d(x, (2, 4))
            self.flatten_size = x.numel()
    
    def forward(self, x):
        x = leaky_relu(self.bn1(self.conv1(x)))
        x = self.se1(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = F.adaptive_avg_pool2d(x, (2, 4))
        x = x.view(x.size(0), -1)
        
        x = leaky_relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        x = leaky_relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)
        x = leaky_relu(self.bn_fc3(self.fc3(x)))
        x = self.dropout3(x)
        x = self.fc4(x)
        
        return x

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1)):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=stride, padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = leaky_relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = leaky_relu(out)
        return out

class LocalizationUNet(nn.Module):
    def __init__(self, num_antennas=8, num_samples=1024):
        super(LocalizationUNet, self).__init__()
        
        self.num_antennas = num_antennas
        self.num_samples = num_samples
        
        self.enc1 = self._encoder_block(2, 64)
        self.enc2 = self._encoder_block(64, 128)
        self.enc3 = self._encoder_block(128, 256)
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )
        
        self.dec1 = self._decoder_block(256, 256, 128)
        self.dec2 = self._decoder_block(128, 128, 64)
        self.dec3 = self._decoder_block(64, 64, 32)
        
        self._initialize_fc_layers()
        
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 3)
    
    def _encoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d((1, 2))
        )
    
    def _decoder_block(self, in_ch, skip_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Upsample(scale_factor=(1, 2), mode='bilinear', align_corners=False)
        )
    
    def _initialize_fc_layers(self):
        with torch.no_grad():
            x = torch.randn(1, 2, self.num_antennas, self.num_samples)
            x = self.enc1(x)
            x = self.enc2(x)
            x = self.enc3(x)
            x = self.bottleneck(x)
            x = F.adaptive_avg_pool2d(x, (1, 4))
            self.flatten_size = x.numel()
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        
        b = self.bottleneck(e3)
        
        x = F.adaptive_avg_pool2d(b, (1, 4))
        x = x.view(x.size(0), -1)
        
        x = leaky_relu(self.fc1(x))
        x = self.dropout1(x)
        x = leaky_relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x


def get_model(model_type='cnn', num_antennas=8, num_samples=1024):
    if model_type == 'cnn':
        return LocalizationCNN(num_antennas, num_samples)
    elif model_type == 'resnet':
        return LocalizationResNet(num_antennas, num_samples)
    elif model_type == 'unet':
        return LocalizationUNet(num_antennas, num_samples)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
