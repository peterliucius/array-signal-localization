
import numpy as np
import torch
import os
import matplotlib
matplotlib.use('Agg')

from signal_generator import SignalGenerator
from model import get_model
from dataset import create_dataloaders, ArraySignalDataset
from train import Trainer

def test_signal_generator():
    print('测试信号生成器...')
    generator = SignalGenerator(num_antennas=8, carrier_freq=2.4e9, sampling_rate=10e6)
    target_pos = generator.generate_target_position()
    print(f'生成目标位置: {target_pos}')
    
    array_signal = generator.generate_array_signal(target_pos, num_samples=512, snr_db=10)
    print(f'阵列信号形状: {array_signal.shape}')
    print(f'信号类型: {type(array_signal)}')
    print('信号生成器测试通过！\n')
    return generator

def test_dataset(generator):
    print('测试数据集生成...')
    signals, positions = generator.generate_dataset(num_samples=200, num_signal_samples=256, snr_range=(5, 15))
    print(f'数据集大小 - 信号: {signals.shape}, 位置: {positions.shape}')
    
    train_loader, val_loader, test_loader, norm_params = create_dataloaders(
        signals, positions, batch_size=16
    )
    print(f'训练集: {len(train_loader.dataset)}, 验证集: {len(val_loader.dataset)}, 测试集: {len(test_loader.dataset)}')
    
    signals_batch, positions_batch = next(iter(train_loader))
    print(f'批次信号形状: {signals_batch.shape}')
    print(f'批次位置形状: {positions_batch.shape}')
    print('数据集测试通过！\n')
    return train_loader, val_loader, test_loader, norm_params

def test_model():
    print('测试模型初始化...')
    model = get_model(model_type='cnn', num_antennas=8, num_samples=256)
    print(f'模型参数数量: {sum(p.numel() for p in model.parameters())}')
    
    test_input = torch.randn(2, 2, 8, 256)
    with torch.no_grad():
        output = model(test_input)
    print(f'模型输出形状: {output.shape}')
    print('模型测试通过！\n')
    return model

def test_training(model, train_loader, val_loader, norm_params):
    print('测试训练流程...')
    trainer = Trainer(model)
    trainer.compile(learning_rate=1e-3, optimizer_type='adam')
    
    history = trainer.fit(
        train_loader, val_loader,
        epochs=3,
        norm_params=norm_params,
        save_path='test_model.pth'
    )
    print(f'训练完成！最终训练损失: {history["train_losses"][-1]:.6f}')
    print('训练测试通过！\n')
    return trainer, history

def main():
    print('=' * 60)
    print('基于深度学习的低空目标定位系统 - 简化测试')
    print('=' * 60)
    
    try:
        generator = test_signal_generator()
        train_loader, val_loader, test_loader, norm_params = test_dataset(generator)
        model = test_model()
        trainer, history = test_training(model, train_loader, val_loader, norm_params)
        
        print('测试模型加载和推理...')
        trainer.load_model('test_model.pth')
        test_results = trainer.test(test_loader, norm_params=norm_params)
        
        print('\n' + '=' * 60)
        print('所有测试通过！')
        print('=' * 60)
        
    except Exception as e:
        print(f'\n测试过程中发生错误: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
