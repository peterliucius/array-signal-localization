
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

sns.set_style('whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class Evaluator:
    def __init__(self):
        pass
    
    def plot_training_history(self, history, save_path=None):
        """
        绘制训练历史曲线
        :param history: 训练历史字典
        :param save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history['train_losses'], label='Training Loss', linewidth=2)
        ax.plot(history['val_losses'], label='Validation Loss', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title('Training & Validation Loss', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Training history plot saved to {save_path}')
        
        plt.show()
        plt.close()
    
    def plot_position_errors(self, test_results, save_path=None):
        """
        绘制定位误差分布图
        :param test_results: 测试结果字典
        :param save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(test_results['errors'], bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(test_results['mean_error'], color='r', linestyle='--', linewidth=2, label=f'Mean: {test_results["mean_error"]:.2f} m')
        axes[0].axvline(test_results['median_error'], color='g', linestyle='--', linewidth=2, label=f'Median: {test_results['median_error']:.2f} m')
        axes[0].set_xlabel('Positioning Error (m)', fontsize=12)
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Positioning Error Distribution', fontsize=14)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        axes[1].boxplot(test_results['errors'])
        axes[1].set_ylabel('Positioning Error (m)', fontsize=12)
        axes[1].set_title('Box Plot of Positioning Error', fontsize=14)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Position error plot saved to {save_path}')
        
        plt.show()
        plt.close()
    
    def plot_3d_positions(self, test_results, num_samples=100, save_path=None):
        """
        绘制3D位置对比图
        :param test_results: 测试结果字典
        :param num_samples: 显示的样本数量
        :param save_path: 保存路径
        """
        fig = plt.figure(figsize=(14, 6))
        
        ax1 = fig.add_subplot(121, projection='3d')
        idx = np.random.choice(len(test_results['positions']), min(num_samples, len(test_results['positions'])), replace=False)
        
        ax1.scatter(test_results['positions'][idx, 0], test_results['positions'][idx, 1], test_results['positions'][idx, 2], 
                   c='blue', marker='o', s=50, alpha=0.6, label='True Position')
        ax1.scatter(test_results['outputs'][idx, 0], test_results['outputs'][idx, 1], test_results['outputs'][idx, 2], 
                   c='red', marker='^', s=50, alpha=0.6, label='Predicted Position')
        
        for i in idx:
            ax1.plot([test_results['positions'][i, 0], test_results['outputs'][i, 0]],
                    [test_results['positions'][i, 1], test_results['outputs'][i, 1]],
                    [test_results['positions'][i, 2], test_results['outputs'][i, 2]],
                    'k--', linewidth=1, alpha=0.3)
        
        ax1.set_xlabel('X (m)', fontsize=11)
        ax1.set_ylabel('Y (m)', fontsize=11)
        ax1.set_zlabel('Z (m)', fontsize=11)
        ax1.set_title('3D Position Comparison (True vs Predicted)', fontsize=13)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(122)
        ax2.scatter(test_results['positions'][idx, 0], test_results['positions'][idx, 1], 
                   c='blue', marker='o', s=50, alpha=0.6, label='True Position')
        ax2.scatter(test_results['outputs'][idx, 0], test_results['outputs'][idx, 1], 
                   c='red', marker='^', s=50, alpha=0.6, label='Predicted Position')
        ax2.set_xlabel('X (m)', fontsize=11)
        ax2.set_ylabel('Y (m)', fontsize=11)
        ax2.set_title('XY Plane Comparison', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.axis('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'3D positions plot saved to {save_path}')
        
        plt.show()
        plt.close()
    
    def plot_error_vs_distance(self, test_results, save_path=None):
        """
        绘制误差与距离的关系
        :param test_results: 测试结果字典
        :param save_path: 保存路径
        """
        distances = np.linalg.norm(test_results['positions'], axis=1)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].scatter(distances, test_results['errors'], alpha=0.6, s=30)
        axes[0].set_xlabel('Target Distance (m)', fontsize=12)
        axes[0].set_ylabel('Positioning Error (m)', fontsize=12)
        axes[0].set_title('Positioning Error vs Target Distance', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        z_coords = test_results['positions'][:, 2]
        axes[1].scatter(z_coords, test_results['errors'], alpha=0.6, s=30, c='g')
        axes[1].set_xlabel('Altitude Z (m)', fontsize=12)
        axes[1].set_ylabel('Positioning Error (m)', fontsize=12)
        axes[1].set_title('Positioning Error vs Altitude', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Error vs distance plot saved to {save_path}')
        
        plt.show()
        plt.close()
    
    def plot_coordinate_errors(self, test_results, save_path=None):
        """
        绘制各坐标轴的误差分布
        :param test_results: 测试结果字典
        :param save_path: 保存路径
        """
        coord_errors = test_results['outputs'] - test_results['positions']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        coords = ['X', 'Y', 'Z']
        colors = ['r', 'g', 'b']
        
        for i in range(3):
            axes[i].hist(coord_errors[:, i], bins=30, edgecolor='black', alpha=0.7, color=colors[i])
            axes[i].axvline(np.mean(coord_errors[:, i]), color='k', linestyle='--', linewidth=2, 
                           label=f'Mean: {np.mean(coord_errors[:, i]):.2f} m')
            axes[i].set_xlabel(f'{coords[i]} Axis Error (m)', fontsize=12)
            axes[i].set_ylabel('Count', fontsize=12)
            axes[i].set_title(f'{coords[i]} Axis Error Distribution', fontsize=14)
            axes[i].legend(fontsize=10)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Coordinate error plot saved to {save_path}')
        
        plt.show()
        plt.close()
    
    def generate_report(self, test_results, history, save_path='evaluation_report.txt'):
        """
        生成评估报告
        :param test_results: 测试结果字典
        :param history: 训练历史字典
        :param save_path: 保存路径
        """
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('=' * 60 + '\n')
            f.write('Deep Learning Based Low-Altitude Target Localization System\n')
            f.write('Evaluation Report\n')
            f.write('=' * 60 + '\n\n')
            
            final_train_loss = history['train_losses'][-1] if history['train_losses'] else 0
            best_val_loss = min(history['val_losses']) if history['val_losses'] else 0
            f.write('1. Training Results\n')
            f.write('-' * 60 + '\n')
            f.write(f'Final Training Loss: {final_train_loss:.6f}\n')
            f.write(f'Best Validation Loss: {best_val_loss:.6f}\n\n')
            
            f.write('2. Test Results\n')
            f.write('-' * 60 + '\n')
            f.write(f'Test MSE Loss: {test_results["test_loss"]:.4f}\n')
            f.write(f'Mean Positioning Error: {test_results["mean_error"]:.2f} m\n')
            f.write(f'Std of Positioning Error: {test_results["std_error"]:.2f} m\n')
            f.write(f'Median Positioning Error: {test_results["median_error"]:.2f} m\n')
            f.write(f'Max Positioning Error: {np.max(test_results["errors"]):.2f} m\n')
            f.write(f'Min Positioning Error: {np.min(test_results["errors"]):.2f} m\n\n')
            
            f.write('3. Error Statistics\n')
            f.write('-' * 60 + '\n')
            for p in [50, 75, 90, 95]:
                f.write(f'{p}th Percentile Error: {np.percentile(test_results["errors"], p):.2f} m\n')
            
            f.write('\n' + '=' * 60 + '\n')
            f.write('Generated at: ' + str(np.datetime64('now')) + '\n')
            f.write('=' * 60 + '\n')
        
        print(f'Evaluation report saved to {save_path}')
