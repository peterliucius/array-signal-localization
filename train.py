
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from dataset import inverse_normalize

class Trainer:
    def __init__(self, model, device=None):
        """
        初始化训练器
        :param model: 要训练的模型
        :param device: 训练设备 ('cuda' 或 'cpu')
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = None
        self.scheduler = None
        
        self.train_losses = []
        self.val_losses = []
        
    def compile(self, learning_rate=1e-3, optimizer_type='adam'):
        """
        编译模型，设置优化器
        :param learning_rate: 学习率
        :param optimizer_type: 优化器类型 ('adam', 'sgd', 或 'adamw')
        """
        if optimizer_type == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_type == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        elif optimizer_type == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.5)
        
    def train_epoch(self, train_loader, norm_params=None):
        """
        训练一个epoch
        :param train_loader: 训练数据加载器
        :param norm_params: 归一化参数
        :return: 平均训练损失
        """
        self.model.train()
        total_loss = 0.0
        total_position_error = 0.0
        
        progress_bar = tqdm(train_loader, desc='Training')
        for signals, positions in progress_bar:
            signals = signals.to(self.device)
            positions = positions.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(signals)
            loss = self.criterion(outputs, positions)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if norm_params is not None:
                outputs_np = outputs.detach().cpu().numpy()
                positions_np = positions.detach().cpu().numpy()
                outputs_original = inverse_normalize(outputs_np, norm_params)
                positions_original = inverse_normalize(positions_np, norm_params)
                position_error = np.mean(np.linalg.norm(outputs_original - positions_original, axis=1))
                total_position_error += position_error
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        avg_position_error = total_position_error / len(train_loader) if norm_params is not None else 0
        
        return avg_loss, avg_position_error
    
    def validate(self, val_loader, norm_params=None):
        """
        验证模型
        :param val_loader: 验证数据加载器
        :param norm_params: 归一化参数
        :return: 平均验证损失
        """
        self.model.eval()
        total_loss = 0.0
        total_position_error = 0.0
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc='Validating')
            for signals, positions in progress_bar:
                signals = signals.to(self.device)
                positions = positions.to(self.device)
                
                outputs = self.model(signals)
                loss = self.criterion(outputs, positions)
                
                total_loss += loss.item()
                
                if norm_params is not None:
                    outputs_np = outputs.cpu().numpy()
                    positions_np = positions.cpu().numpy()
                    outputs_original = inverse_normalize(outputs_np, norm_params)
                    positions_original = inverse_normalize(positions_np, norm_params)
                    position_error = np.mean(np.linalg.norm(outputs_original - positions_original, axis=1))
                    total_position_error += position_error
                
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(val_loader)
        avg_position_error = total_position_error / len(val_loader) if norm_params is not None else 0
        
        return avg_loss, avg_position_error
    
    def fit(self, train_loader, val_loader, epochs=50, norm_params=None, save_path='best_model.pth', early_stopping_patience=10):
        """
        训练模型
        :param train_loader: 训练数据加载器
        :param val_loader: 验证数据加载器
        :param epochs: 训练轮数
        :param norm_params: 归一化参数
        :param save_path: 最佳模型保存路径
        :param early_stopping_patience: 早停耐心值
        :return: 训练历史
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f'\nEpoch {epoch + 1}/{epochs}')
            print('-' * 50)
            
            train_loss, train_pos_error = self.train_epoch(train_loader, norm_params)
            val_loss, val_pos_error = self.validate(val_loader, norm_params)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            self.scheduler.step(val_loss)
            
            print(f'Train Loss: {train_loss:.6f}', end='')
            if norm_params:
                print(f' | Train Position Error: {train_pos_error:.2f} m', end='')
            print()
            
            print(f'Val Loss: {val_loss:.6f}', end='')
            if norm_params:
                print(f' | Val Position Error: {val_pos_error:.2f} m', end='')
            print()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'loss': best_val_loss,
                }, save_path)
                print(f'Model saved to {save_path}')
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f'Early stopping triggered after {epoch + 1} epochs')
                    break
        
        print(f'\nTraining complete! Best Val Loss: {best_val_loss:.6f}')
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
    
    def test(self, test_loader, norm_params=None):
        """
        测试模型
        :param test_loader: 测试数据加载器
        :param norm_params: 归一化参数
        :return: 测试结果
        """
        self.model.eval()
        all_outputs = []
        all_positions = []
        
        with torch.no_grad():
            for signals, positions in tqdm(test_loader, desc='Testing'):
                signals = signals.to(self.device)
                outputs = self.model(signals)
                
                all_outputs.append(outputs.cpu().numpy())
                all_positions.append(positions.cpu().numpy())
        
        all_outputs = np.concatenate(all_outputs, axis=0)
        all_positions = np.concatenate(all_positions, axis=0)
        
        if norm_params is not None:
            all_outputs = inverse_normalize(all_outputs, norm_params)
            all_positions = inverse_normalize(all_positions, norm_params)
        
        position_errors = np.linalg.norm(all_outputs - all_positions, axis=1)
        mean_error = np.mean(position_errors)
        std_error = np.std(position_errors)
        median_error = np.median(position_errors)
        
        test_loss = np.mean(np.sum((all_outputs - all_positions) ** 2, axis=1))
        
        print(f'\nTest Results:')
        print(f'Test Loss (MSE): {test_loss:.4f}')
        print(f'Mean Position Error: {mean_error:.2f} m')
        print(f'Std Position Error: {std_error:.2f} m')
        print(f'Median Position Error: {median_error:.2f} m')
        
        return {
            'outputs': all_outputs,
            'positions': all_positions,
            'errors': position_errors,
            'mean_error': mean_error,
            'std_error': std_error,
            'median_error': median_error,
            'test_loss': test_loss,
        }
    
    def load_model(self, checkpoint_path):
        """
        加载模型
        :param checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f'Model loaded from {checkpoint_path}')
