#!/usr/bin/env python3
"""
唇形同步模块
支持:
1. Wav2Lip (主要方案)
2. SadTalker (备选方案)
"""

import os
import sys
import subprocess
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple, List
from dataclasses import dataclass

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置 FFmpeg 路径 (优先使用系统安装的 FFmpeg)
def _get_ffmpeg_exe():
    """获取 FFmpeg 可执行文件路径"""
    # 首先检查已知路径
    ffmpeg_paths = [
        os.path.expanduser('~/bin/ffmpeg'),  # 用户安装
        '/usr/local/bin/ffmpeg',  # Homebrew Intel
        '/opt/homebrew/bin/ffmpeg',  # Apple Silicon Homebrew
    ]
    for path in ffmpeg_paths:
        if os.path.isfile(path):
            return path

    # 检查系统 PATH
    import shutil
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg

    # 使用 imageio-ffmpeg 作为后备
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return 'ffmpeg'  # 回退到系统默认

def _get_ffprobe_exe():
    """获取 FFprobe 可执行文件路径"""
    # 首先检查已知路径
    ffprobe_paths = [
        os.path.expanduser('~/bin/ffprobe'),  # 用户安装
        '/usr/local/bin/ffprobe',  # Homebrew Intel
        '/opt/homebrew/bin/ffprobe',  # Apple Silicon Homebrew
    ]
    for path in ffprobe_paths:
        if os.path.isfile(path):
            return path

    # 检查系统 PATH
    import shutil
    ffprobe = shutil.which('ffprobe')
    if ffprobe:
        return ffprobe

    # 使用 imageio-ffmpeg 目录中的包装脚本
    try:
        import imageio_ffmpeg
        ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
        wrapper = os.path.join(ffmpeg_dir, 'ffprobe')
        if os.path.exists(wrapper):
            return wrapper
    except ImportError:
        pass

    return 'ffprobe'  # 回退到系统默认

FFMPEG_EXE = _get_ffmpeg_exe()
FFPROBE_EXE = _get_ffprobe_exe()

# 尝试导入依赖
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    logger.warning("OpenCV 未安装，请运行: pip install opencv-python")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch 未安装")

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


@dataclass
class LipSyncResult:
    """唇形同步结果"""
    success: bool
    output_path: Optional[str] = None
    duration: float = 0.0
    fps: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    processing_time: float = 0.0
    error: Optional[str] = None


class BaseLipSync:
    """唇形同步基类"""
    
    def __init__(self, device: str = 'auto'):
        """
        初始化
        
        Args:
            device: 'auto', 'mps', 'cuda', 'cpu'
        """
        if device == 'auto':
            self.device = self._detect_device()
        else:
            self.device = device
        
        logger.info(f"使用设备: {self.device}")
        self.model = None
        self.model_loaded = False
    
    def _detect_device(self) -> str:
        """自动检测最佳设备"""
        if not TORCH_AVAILABLE:
            return 'cpu'
        
        if torch.backends.mps.is_available():
            return 'mps'
        elif torch.cuda.is_available():
            return 'cuda'
        else:
            return 'cpu'
    
    def get_video_info(self, video_path: str) -> dict:
        """
        获取视频信息
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            包含 fps, width, height, duration 的字典
        """
        if not CV2_AVAILABLE:
            # 使用 ffprobe
            return self._get_video_info_ffprobe(video_path)
        
        cap = cv2.VideoCapture(video_path)
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': 0.0
        }
        
        if info['fps'] > 0:
            info['duration'] = info['frame_count'] / info['fps']
        
        cap.release()
        return info
    
    def _get_video_info_ffprobe(self, video_path: str) -> dict:
        """使用 ffprobe 获取视频信息"""
        cmd = [
            FFPROBE_EXE, '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,nb_frames',
            '-show_entries', 'format=duration',
            '-of', 'json',
            video_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            return {'fps': 25, 'width': 0, 'height': 0, 'duration': 0, 'frame_count': 0}
        
        import json
        data = json.loads(result.stdout)
        
        stream = data.get('streams', [{}])[0]
        format_info = data.get('format', {})
        
        # 解析帧率
        fps_str = stream.get('r_frame_rate', '25/1')
        if '/' in fps_str:
            num, den = fps_str.split('/')
            fps = float(num) / float(den) if float(den) != 0 else 25
        else:
            fps = float(fps_str)
        
        return {
            'fps': fps,
            'width': int(stream.get('width', 0)),
            'height': int(stream.get('height', 0)),
            'duration': float(format_info.get('duration', 0)),
            'frame_count': int(stream.get('nb_frames', 0))
        }
    
    def get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        cmd = [
            FFPROBE_EXE, '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            audio_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        try:
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def sync(self, video_path: str, audio_path: str, output_path: str, **kwargs) -> LipSyncResult:
        """
        执行唇形同步 (子类实现)
        """
        raise NotImplementedError


class Wav2LipEngine(BaseLipSync):
    """
    Wav2Lip 唇形同步引擎
    """
    
    # 支持的模型
    MODELS = {
        'wav2lip': 'wav2lip.pth',
        'wav2lip_gan': 'wav2lip_gan.pth'
    }
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 model_type: str = 'wav2lip_gan',
                 checkpoints_dir: str = 'checkpoints',
                 **kwargs):
        """
        初始化 Wav2Lip 引擎
        
        Args:
            model_path: 模型文件路径 (可选)
            model_type: 模型类型 ('wav2lip' 或 'wav2lip_gan')
            checkpoints_dir: 模型目录
        """
        super().__init__(**kwargs)
        
        self.checkpoints_dir = Path(checkpoints_dir)
        
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = self.checkpoints_dir / self.MODELS.get(model_type, 'wav2lip_gan.pth')
        
        self.wav2lip_dir = Path(__file__).parent / 'Wav2Lip'
    
    def load_model(self):
        """加载模型"""
        if self.model_loaded:
            return True
        
        if not self.model_path.exists():
            logger.error(f"模型文件不存在: {self.model_path}")
            logger.info("请从以下地址下载模型:")
            logger.info("https://github.com/Rudrabha/Wav2Lip#getting-the-weights")
            return False
        
        # 检查 Wav2Lip 目录
        if not self.wav2lip_dir.exists():
            logger.error(f"Wav2Lip 目录不存在: {self.wav2lip_dir}")
            logger.info("请运行: git clone https://github.com/Rudrabha/Wav2Lip.git")
            return False
        
        try:
            # 这里应该加载实际的 Wav2Lip 模型
            # 由于 Wav2Lip 的实现比较复杂，这里使用命令行调用
            logger.info(f"模型路径: {self.model_path}")
            logger.info(f"Wav2Lip 目录: {self.wav2lip_dir}")
            self.model_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False
    
    def sync(self, 
             video_path: str, 
             audio_path: str, 
             output_path: str,
             fps: int = 25,
             resize_factor: int = 1,
             face_det_batch_size: int = 4,
             wav2lip_batch_size: int = 8,
             **kwargs) -> LipSyncResult:
        """
        执行唇形同步
        
        Args:
            video_path: 输入视频路径
            audio_path: 音频路径
            output_path: 输出视频路径
            fps: 输出帧率
            resize_factor: 缩放因子 (1=原始, 2=缩小一半)
            face_det_batch_size: 人脸检测批大小
            wav2lip_batch_size: Wav2Lip 批大小
        """
        import time
        start_time = time.time()
        
        # 检查文件
        if not Path(video_path).exists():
            return LipSyncResult(success=False, error=f"视频文件不存在: {video_path}")
        if not Path(audio_path).exists():
            return LipSyncResult(success=False, error=f"音频文件不存在: {audio_path}")
        
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 尝试加载模型
        if not self.load_model():
            # 使用后备方案
            return self._fallback_sync(video_path, audio_path, output_path)
        
        try:
            # 使用 Wav2Lip 命令行接口
            result = self._run_wav2lip_cli(
                video_path=video_path,
                audio_path=audio_path,
                output_path=output_path,
                fps=fps,
                resize_factor=resize_factor,
                face_det_batch_size=face_det_batch_size,
                wav2lip_batch_size=wav2lip_batch_size
            )
            
            if result.success:
                result.processing_time = time.time() - start_time
                return result
            else:
                # Wav2Lip 失败，使用后备
                logger.warning(f"Wav2Lip 失败: {result.error}，使用后备方案")
                return self._fallback_sync(video_path, audio_path, output_path)
                
        except Exception as e:
            logger.error(f"唇形同步失败: {e}")
            return LipSyncResult(
                success=False,
                error=str(e),
                processing_time=time.time() - start_time
            )
    
    def _run_wav2lip_cli(self, video_path, audio_path, output_path, **kwargs) -> LipSyncResult:
        """运行 Wav2Lip 命令行"""
        
        # 构建 Wav2Lip 命令
        inference_script = self.wav2lip_dir / 'inference.py'
        
        if not inference_script.exists():
            return LipSyncResult(
                success=False,
                error=f"Wav2Lip 推理脚本不存在: {inference_script}"
            )
        
        # 转换为绝对路径
        video_path = str(Path(video_path).resolve())
        audio_path = str(Path(audio_path).resolve())
        output_path = str(Path(output_path).resolve())
        
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            sys.executable,
            str(inference_script),
            '--checkpoint_path', str(self.model_path.resolve()),
            '--face', video_path,
            '--audio', audio_path,
            '--outfile', output_path,  # 直接输出到目标路径
            '--fps', str(kwargs.get('fps', 25)),
            '--resize_factor', str(kwargs.get('resize_factor', 1)),
            '--face_det_batch_size', str(kwargs.get('face_det_batch_size', 4)),
            '--wav2lip_batch_size', str(kwargs.get('wav2lip_batch_size', 4)),
        ]
        
        # 设置设备
        if self.device == 'cpu':
            cmd.append('--no_cuda')
        
        logger.info(f"运行 Wav2Lip: {' '.join(cmd)}")
        
        # 运行
        # 设置环境变量 (确保 ffmpeg 在 PATH 中)
        env = os.environ.copy()
        ffmpeg_dir = os.path.dirname(FFMPEG_EXE)
        if ffmpeg_dir and ffmpeg_dir not in env.get('PATH', ''):
            env['PATH'] = ffmpeg_dir + os.pathsep + env.get('PATH', '')
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.wav2lip_dir),
            env=env
        )
        
        if result.returncode != 0:
            logger.error(f"Wav2Lip 错误: {result.stderr}")
            return LipSyncResult(
                success=False,
                error=result.stderr[:500] if result.stderr else "Wav2Lip 运行失败"
            )
        
        # 检查输出文件
        if Path(output_path).exists():
            # 获取视频信息
            info = self.get_video_info(output_path)
            
            return LipSyncResult(
                success=True,
                output_path=output_path,
                duration=info['duration'],
                fps=info['fps'],
                resolution=(info['width'], info['height'])
            )
        
        return LipSyncResult(
            success=False,
            error="Wav2Lip 未生成输出文件"
        )
    
    def _fallback_sync(self, video_path: str, audio_path: str, output_path: str) -> LipSyncResult:
        """
        后备方案：简单的音视频合成
        不进行唇形同步，只是替换音频
        """
        import time
        start_time = time.time()
        
        logger.warning("使用后备方案：仅替换音频，不进行唇形同步")
        
        # 使用 FFmpeg 合并音视频
        cmd = [
            FFMPEG_EXE, '-y',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'libx264',
            '-c:a', 'aac',
            '-map', '0:v:0',
            '-map', '1:a:0',
            '-shortest',
            output_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            return LipSyncResult(
                success=False,
                error=f"FFmpeg 错误: {result.stderr}",
                processing_time=time.time() - start_time
            )
        
        info = self.get_video_info(output_path)
        
        return LipSyncResult(
            success=True,
            output_path=output_path,
            duration=info['duration'],
            fps=info['fps'],
            resolution=(info['width'], info['height']),
            processing_time=time.time() - start_time
        )


class SadTalkerEngine(BaseLipSync):
    """
    SadTalker 唇形同步引擎
    备选方案，对 M1 兼容性更好
    """
    
    def __init__(self, 
                 checkpoint_dir: str = 'checkpoints',
                 **kwargs):
        """
        初始化 SadTalker 引擎
        
        Args:
            checkpoint_dir: 模型目录
        """
        super().__init__(**kwargs)
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.sadtalker_dir = Path(__file__).parent / 'SadTalker'
    
    def load_model(self):
        """加载模型"""
        if self.model_loaded:
            return True
        
        if not self.sadtalker_dir.exists():
            logger.error(f"SadTalker 目录不存在: {self.sadtalker_dir}")
            logger.info("请运行: git clone https://github.com/OpenTalker/SadTalker.git")
            return False
        
        # TODO: 实际加载模型
        logger.info("SadTalker 模型加载尚未完全实现")
        self.model_loaded = True
        return True
    
    def sync(self, video_path: str, audio_path: str, output_path: str, **kwargs) -> LipSyncResult:
        """执行唇形同步"""
        # TODO: 实现 SadTalker 推理
        logger.warning("SadTalker 尚未完全实现，使用后备方案")
        
        engine = Wav2LipEngine()
        return engine._fallback_sync(video_path, audio_path, output_path)


class LipSyncPipeline:
    """
    唇形同步流水线
    整合预处理、唇形同步、后处理
    """
    
    def __init__(self, 
                 engine: str = 'wav2lip',
                 enhance_face: bool = False,
                 **kwargs):
        """
        初始化流水线
        
        Args:
            engine: 引擎类型 ('wav2lip', 'sadtalker')
            enhance_face: 是否增强人脸
        """
        self.enhance_face = enhance_face
        
        if engine == 'wav2lip':
            self.engine = Wav2LipEngine(**kwargs)
        elif engine == 'sadtalker':
            self.engine = SadTalkerEngine(**kwargs)
        else:
            logger.warning(f"未知引擎 '{engine}'，使用 wav2lip")
            self.engine = Wav2LipEngine(**kwargs)
        
        self.face_enhancer = None
    
    def process(self, 
                video_path: str,
                audio_path: str,
                output_path: str,
                preprocess: bool = True,
                **kwargs) -> LipSyncResult:
        """
        完整处理流程
        
        Args:
            video_path: 形象视频
            audio_path: 音频
            output_path: 输出
            preprocess: 是否预处理视频
        """
        import time
        start_time = time.time()
        
        # 1. 预处理
        if preprocess:
            video_path = self._preprocess_video(video_path)
        
        # 2. 唇形同步
        result = self.engine.sync(video_path, audio_path, output_path, **kwargs)
        
        if not result.success:
            return result
        
        # 3. 人脸增强
        if self.enhance_face:
            output_path = self._enhance_face(output_path)
            result.output_path = output_path
        
        result.processing_time = time.time() - start_time
        return result
    
    def _preprocess_video(self, video_path: str) -> str:
        """
        预处理视频
        
        - 确保正确格式
        - 调整分辨率
        - 提取关键帧
        """
        # 暂时跳过预处理
        # TODO: 实现视频预处理
        return video_path
    
    def _enhance_face(self, video_path: str) -> str:
        """
        使用 GFPGAN 增强人脸
        """
        try:
            import gfpgan
            # TODO: 实现 GFPGAN 增强
            logger.info("人脸增强尚未实现")
            return video_path
        except ImportError:
            logger.warning("GFPGAN 未安装，跳过人脸增强")
            return video_path


# 便捷函数
def lip_sync(video_path: str, 
             audio_path: str, 
             output_path: str,
             engine: str = 'wav2lip',
             **kwargs) -> LipSyncResult:
    """
    快速唇形同步
    
    Args:
        video_path: 视频路径
        audio_path: 音频路径
        output_path: 输出路径
        engine: 引擎类型
        
    Returns:
        LipSyncResult
    """
    pipeline = LipSyncPipeline(engine=engine)
    return pipeline.process(video_path, audio_path, output_path, **kwargs)


def get_video_duration(video_path: str) -> float:
    """获取视频时长"""
    sync = BaseLipSync()
    info = sync.get_video_info(video_path)
    return info.get('duration', 0)


# 命令行接口
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='唇形同步工具')
    parser.add_argument('--video', '-v', required=True, help='输入视频')
    parser.add_argument('--audio', '-a', required=True, help='输入音频')
    parser.add_argument('--output', '-o', default='output.mp4', help='输出视频')
    parser.add_argument('--engine', '-e', default='wav2lip', 
                       choices=['wav2lip', 'sadtalker'],
                       help='同步引擎')
    parser.add_argument('--info', '-i', help='获取视频信息')
    
    args = parser.parse_args()
    
    if args.info:
        sync = BaseLipSync()
        info = sync.get_video_info(args.info)
        print(f"视频信息:")
        print(f"  分辨率: {info['width']}x{info['height']}")
        print(f"  帧率: {info['fps']}")
        print(f"  时长: {info['duration']:.2f}s")
        print(f"  帧数: {info['frame_count']}")
    else:
        print(f"处理中...")
        print(f"  视频: {args.video}")
        print(f"  音频: {args.audio}")
        print(f"  引擎: {args.engine}")
        
        result = lip_sync(args.video, args.audio, args.output, args.engine)
        
        if result.success:
            print(f"\n✅ 处理完成!")
            print(f"  输出: {result.output_path}")
            print(f"  时长: {result.duration:.2f}s")
            print(f"  耗时: {result.processing_time:.2f}s")
        else:
            print(f"\n❌ 处理失败: {result.error}")