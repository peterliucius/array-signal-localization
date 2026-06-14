
import numpy as np
from scipy import signal

class SignalGenerator:
    def __init__(self, num_antennas=8, carrier_freq=2.4e9, sampling_rate=10e6,
                 num_antennas_x=None, num_antennas_y=None,
                 use_path_loss=False, path_loss_exponent=2.0, reference_distance=1.0):
        """
        初始化信号生成器
        :param num_antennas: 阵列天线数量 (用于均匀线阵 ULA)
        :param carrier_freq: 载波频率 (Hz)
        :param sampling_rate: 采样率 (Hz)
        :param num_antennas_x: URA阵列X方向天线数
        :param num_antennas_y: URA阵列Y方向天线数
        :param use_path_loss: 是否使用路径损耗
        :param path_loss_exponent: 路径损耗指数
        :param reference_distance: 参考距离
        """
        self.carrier_freq = carrier_freq
        self.sampling_rate = sampling_rate
        self.wavelength = 3e8 / carrier_freq
        self.antenna_spacing = self.wavelength / 2
        self.use_path_loss = use_path_loss
        self.path_loss_exponent = path_loss_exponent
        self.reference_distance = reference_distance
        
        if num_antennas_x is not None and num_antennas_y is not None:
            self.num_antennas_x = num_antennas_x
            self.num_antennas_y = num_antennas_y
            self.num_antennas = num_antennas_x * num_antennas_y
            self.array_type = 'URA'
        else:
            self.num_antennas = num_antennas
            self.num_antennas_x = num_antennas
            self.num_antennas_y = 1
            self.array_type = 'ULA'
        
    def generate_target_position(self, x_range=(-100, 100), y_range=(-100, 100), z_range=(10, 100)):
        """
        生成随机目标位置
        :param x_range: x坐标范围 (米)
        :param y_range: y坐标范围 (米)
        :param z_range: z坐标范围 (米)
        :return: 目标位置 (x, y, z)
        """
        x = np.random.uniform(*x_range)
        y = np.random.uniform(*y_range)
        z = np.random.uniform(*z_range)
        return np.array([x, y, z])
    
    def get_antenna_positions(self):
        """
        获取天线位置 (支持ULA和URA)
        :return: 天线位置数组，形状为 (num_antennas, 3)
        """
        positions = np.zeros((self.num_antennas, 3))
        
        if self.array_type == 'URA':
            idx = 0
            for iy in range(self.num_antennas_y):
                for ix in range(self.num_antennas_x):
                    positions[idx, 0] = ix * self.antenna_spacing
                    positions[idx, 1] = iy * self.antenna_spacing
                    positions[idx, 2] = 0
                    idx += 1
        else:
            for i in range(self.num_antennas):
                positions[i, 0] = i * self.antenna_spacing
        return positions
    
    def compute_time_delays(self, target_pos, antenna_positions):
        """
        计算目标到各天线的时间延迟
        :param target_pos: 目标位置
        :param antenna_positions: 天线位置数组
        :return: 时间延迟数组
        """
        distances = np.linalg.norm(antenna_positions - target_pos, axis=1)
        time_delays = distances / 3e8
        return time_delays
    
    def generate_baseband_signal(self, num_samples=1024):
        """
        生成基带信号
        :param num_samples: 采样点数
        :return: 基带信号
        """
        t = np.arange(num_samples) / self.sampling_rate
        baseband = np.random.randn(num_samples) + 1j * np.random.randn(num_samples)
        return baseband
    
    def apply_multipath(self, signal, target_pos, antenna_pos, num_paths=3):
        """
        应用多径效应
        :param signal: 原始信号
        :param target_pos: 目标位置
        :param antenna_pos: 天线位置
        :param num_paths: 多径数量
        :return: 多径信号
        """
        result = np.zeros_like(signal, dtype=np.complex128)
        
        direct_distance = np.linalg.norm(antenna_pos - target_pos)
        direct_delay = direct_distance / 3e8
        direct_attenuation = 1 / (1 + direct_distance / 100)
        
        result += direct_attenuation * np.roll(signal, int(direct_delay * self.sampling_rate))
        
        for i in range(num_paths - 1):
            reflection_point = target_pos + np.random.randn(3) * 20
            path_distance = np.linalg.norm(reflection_point - target_pos) + np.linalg.norm(antenna_pos - reflection_point)
            path_delay = path_distance / 3e8
            path_attenuation = 0.3 / (1 + path_distance / 100)
            result += path_attenuation * np.roll(signal, int(path_delay * self.sampling_rate)) * np.exp(1j * np.random.uniform(0, 2 * np.pi))
        
        return result
    
    def calculate_path_loss(self, distance):
        """
        计算路径损耗
        :param distance: 传播距离
        :return: 路径损耗因子
        """
        if distance < self.reference_distance:
            return 1.0
        return (self.reference_distance / distance) ** self.path_loss_exponent
    
    def generate_array_signal(self, target_pos, num_samples=1024, snr_db=10, apply_multipath_effect=True):
        """
        生成阵列接收信号
        :param target_pos: 目标位置
        :param num_samples: 采样点数
        :param snr_db: 信噪比 (dB)
        :param apply_multipath_effect: 是否应用多径效应
        :return: 阵列信号，形状为 (num_antennas, num_samples)
        """
        antenna_positions = self.get_antenna_positions()
        array_signal = np.zeros((self.num_antennas, num_samples), dtype=np.complex128)
        
        baseband = self.generate_baseband_signal(num_samples)
        time_delays = self.compute_time_delays(target_pos, antenna_positions)
        
        for i in range(self.num_antennas):
            delayed_signal = np.roll(baseband, int(time_delays[i] * self.sampling_rate))
            
            if apply_multipath_effect:
                delayed_signal = self.apply_multipath(delayed_signal, target_pos, antenna_positions[i])
            
            if self.use_path_loss:
                distance = np.linalg.norm(antenna_positions[i] - target_pos)
                path_loss_factor = self.calculate_path_loss(distance)
                delayed_signal = delayed_signal * path_loss_factor
            
            array_signal[i, :] = delayed_signal
        
        signal_power = np.mean(np.abs(array_signal) ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power / 2) * (np.random.randn(*array_signal.shape) + 1j * np.random.randn(*array_signal.shape))
        array_signal += noise
        
        return array_signal
    
    def generate_dataset(self, num_samples=1000, num_signal_samples=1024, snr_range=(0, 20),
                        x_range=(-100, 100), y_range=(-100, 100), z_range=(10, 100)):
        """
        生成训练数据集
        :param num_samples: 样本数量
        :param num_signal_samples: 每个样本的信号采样点数
        :param snr_range: 信噪比范围
        :param x_range: x坐标范围
        :param y_range: y坐标范围
        :param z_range: z坐标范围
        :return: (signals, positions)
        """
        signals = []
        positions = []
        
        for _ in range(num_samples):
            target_pos = self.generate_target_position(x_range, y_range, z_range)
            snr_db = np.random.uniform(*snr_range)
            array_signal = self.generate_array_signal(target_pos, num_signal_samples, snr_db)
            
            signals.append(array_signal)
            positions.append(target_pos)
        
        return np.array(signals), np.array(positions)
