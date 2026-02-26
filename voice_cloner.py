#!/usr/bin/env python3
"""
声音克隆模块
支持:
1. GPT-SoVITS (高质量中文)
2. OpenVoice (轻量快速)
3. Edge-TTS (备用方案)
"""

import os
import sys
import subprocess
import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置 FFmpeg 路径 (使用 imageio-ffmpeg 作为后备)
def _get_ffmpeg_exe():
    """获取 FFmpeg 可执行文件路径"""
    import shutil
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return 'ffmpeg'

FFMPEG_EXE = _get_ffmpeg_exe()

# 尝试导入可选依赖
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch 未安装，部分功能不可用")

try:
    import torchaudio
    TORCHAUDIO_AVAILABLE = True
except ImportError:
    TORCHAUDIO_AVAILABLE = False

try:
    import librosa
    import soundfile as sf
    AUDIO_LIBS_AVAILABLE = True
except ImportError:
    AUDIO_LIBS_AVAILABLE = False
    logger.warning("音频库未安装，请运行: pip install librosa soundfile")


@dataclass
class VoiceCloneResult:
    """声音克隆结果"""
    success: bool
    audio_path: Optional[str] = None
    duration: float = 0.0
    error: Optional[str] = None


class BaseVoiceCloner:
    """声音克隆器基类"""
    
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
    
    def extract_audio_from_video(self, video_path: str, output_path: Optional[str] = None) -> str:
        """
        从视频中提取音频
        
        Args:
            video_path: 视频文件路径
            output_path: 输出音频路径 (可选)
            
        Returns:
            音频文件路径
        """
        if output_path is None:
            output_path = video_path.rsplit('.', 1)[0] + '.wav'
        
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 使用 ffmpeg 提取音频
        cmd = [
            FFMPEG_EXE, '-y', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', '16000', '-ac', '1',
            output_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"音频提取失败: {result.stderr}")
        
        logger.info(f"音频已提取: {output_path}")
        return output_path
    
    def synthesize(self, text: str, output_path: str, **kwargs) -> VoiceCloneResult:
        """
        合成语音 (子类实现)
        """
        raise NotImplementedError


class EdgeTTSCloner(BaseVoiceCloner):
    """
    Edge-TTS 声音合成器
    使用微软 Edge 的在线 TTS 服务
    """
    
    # 可用的中文声音
    CHINESE_VOICES = {
        'xiaoxiao': 'zh-CN-XiaoxiaoNeural',      # 晓晓 (女, 温柔)
        'yunxi': 'zh-CN-YunxiNeural',            # 云希 (男, 沉稳)
        'yunjian': 'zh-CN-YunjianNeural',        # 云健 (男, 新闻)
        'xiaoyi': 'zh-CN-XiaoyiNeural',          # 晓伊 (女, 甜美)
        'yunfeng': 'zh-CN-YunfengNeural',        # 云枫 (男, 广播)
        'xiaochen': 'zh-CN-XiaochenNeural',      # 晓辰 (女, 温暖)
        'xiaohan': 'zh-CN-XiaohanNeural',        # 晓涵 (女, 活泼)
        'xiaomeng': 'zh-CN-XiaomengNeural',      # 晓梦 (女, 可爱)
        'xiaomo': 'zh-CN-XiaomoNeural',          # 晓墨 (女, 知性)
        'xiaorui': 'zh-CN-XiaoruiNeural',        # 晓睿 (女, 清脆)
        'xiaoshuang': 'zh-CN-XiaoshuangNeural',  # 晓双 (女, 童声)
        'xiaoxuan': 'zh-CN-XiaoxuanNeural',      # 晓萱 (女, 青春)
        'xiaoyan': 'zh-CN-XiaoyanNeural',        # 晓妍 (女, 温婉)
        'xiaoyou': 'zh-CN-XiaoyouNeural',        # 晓悠 (女, 少女)
    }
    
    def __init__(self, voice: str = 'xiaoxiao', **kwargs):
        """
        初始化 Edge-TTS
        
        Args:
            voice: 声音名称或声音ID
        """
        super().__init__(**kwargs)
        
        # 解析声音
        if voice in self.CHINESE_VOICES:
            self.voice_name = self.CHINESE_VOICES[voice]
        else:
            self.voice_name = voice
        
        logger.info(f"使用声音: {self.voice_name}")
    
    def synthesize(self, text: str, output_path: str, 
                   voice: Optional[str] = None,
                   rate: str = '+0%',
                   volume: str = '+0%',
                   **kwargs) -> VoiceCloneResult:
        """
        合成语音
        
        Args:
            text: 要合成的文本
            output_path: 输出音频路径
            voice: 声音名称 (可选，覆盖默认值)
            rate: 语速调整 (如 '+20%', '-10%')
            volume: 音量调整
            
        Returns:
            VoiceCloneResult
        """
        try:
            import edge_tts
            
            # 确定声音
            voice_id = voice if voice else self.voice_name
            if voice in self.CHINESE_VOICES:
                voice_id = self.CHINESE_VOICES[voice]
            
            # 创建通信对象
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice_id,
                rate=rate,
                volume=volume
            )
            
            # 确保输出目录存在
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # 异步保存
            asyncio.run(communicate.save(output_path))
            
            # 获取时长
            duration = self._get_audio_duration(output_path)
            
            logger.info(f"语音合成完成: {output_path} ({duration:.2f}s)")
            
            return VoiceCloneResult(
                success=True,
                audio_path=output_path,
                duration=duration
            )
            
        except ImportError:
            return VoiceCloneResult(
                success=False,
                error="edge-tts 未安装，请运行: pip install edge-tts"
            )
        except Exception as e:
            logger.error(f"语音合成失败: {e}")
            return VoiceCloneResult(
                success=False,
                error=str(e)
            )
    
    def _get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        try:
            import librosa
            y, sr = librosa.load(audio_path, sr=None)
            return len(y) / sr
        except:
            # 使用 ffprobe
            result = subprocess.run([
                'ffprobe', '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                audio_path
            ], capture_output=True, text=True)
            try:
                return float(result.stdout.strip())
            except:
                return 0.0
    
    @classmethod
    def list_voices(cls, language: str = 'zh') -> dict:
        """
        列出可用声音
        
        Args:
            language: 语言 ('zh', 'en')
        """
        if language == 'zh':
            return cls.CHINESE_VOICES
        else:
            # 异步获取所有声音
            async def get_voices():
                import edge_tts
                voices = await edge_tts.list_voices()
                return {v['ShortName']: v for v in voices}
            
            return asyncio.run(get_voices())


class GPTSoVITSCloner(BaseVoiceCloner):
    """
    GPT-SoVITS 声音克隆器
    支持 zero-shot 和微调两种模式
    """
    
    def __init__(self, 
                 pretrained_model_dir: str = 'checkpoints',
                 device: str = 'auto',
                 **kwargs):
        """
        初始化 GPT-SoVITS
        
        Args:
            pretrained_model_dir: 预训练模型目录
            device: 计算设备
        """
        super().__init__(device=device, **kwargs)
        
        self.pretrained_dir = Path(pretrained_model_dir)
        self.s1_model = None  # GPT 模型
        self.s2_model = None  # SoVITS 模型
        self.model_loaded = False
    
    def load_model(self, 
                   s1_path: Optional[str] = None,
                   s2_path: Optional[str] = None):
        """
        加载模型
        
        Args:
            s1_path: GPT 模型路径
            s2_path: SoVITS 模型路径
        """
        try:
            # 检查模型文件
            if s1_path is None:
                s1_path = self.pretrained_dir / 's1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt'
            if s2_path is None:
                s2_path = self.pretrained_dir / 's2G488k.pth'
            
            if not Path(s1_path).exists():
                raise FileNotFoundError(f"GPT 模型不存在: {s1_path}")
            if not Path(s2_path).exists():
                raise FileNotFoundError(f"SoVITS 模型不存在: {s2_path}")
            
            # TODO: 实际加载模型
            # 这里需要根据 GPT-SoVITS 的实际 API 来实现
            logger.warning("GPT-SoVITS 模型加载尚未完全实现")
            logger.info(f"模型路径: S1={s1_path}, S2={s2_path}")
            
            self.model_loaded = True
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def clone_from_audio(self, 
                        reference_audio: str,
                        text: str,
                        output_path: str,
                        reference_text: Optional[str] = None) -> VoiceCloneResult:
        """
        Zero-shot 声音克隆
        
        Args:
            reference_audio: 参考音频 (3-10秒)
            text: 要合成的文本
            output_path: 输出路径
            reference_text: 参考音频对应的文本 (可选但推荐)
        """
        if not self.model_loaded:
            try:
                self.load_model()
            except Exception as e:
                return VoiceCloneResult(
                    success=False,
                    error=f"模型加载失败: {e}"
                )
        
        try:
            # TODO: 实现 GPT-SoVITS 推理
            # 这里需要调用 GPT-SoVITS 的推理接口
            
            # 临时使用 edge-tts 作为后备
            logger.warning("GPT-SoVITS 推理尚未实现，使用 edge-tts 作为后备")
            fallback = EdgeTTSCloner()
            return fallback.synthesize(text, output_path)
            
        except Exception as e:
            logger.error(f"声音克隆失败: {e}")
            return VoiceCloneResult(
                success=False,
                error=str(e)
            )
    
    def synthesize(self, text: str, output_path: str, **kwargs) -> VoiceCloneResult:
        """合成语音"""
        reference_audio = kwargs.get('reference_audio')
        reference_text = kwargs.get('reference_text')
        
        if reference_audio:
            return self.clone_from_audio(reference_audio, text, output_path, reference_text)
        else:
            # 没有参考音频，使用 edge-tts
            fallback = EdgeTTSCloner()
            return fallback.synthesize(text, output_path)


class VoiceClonerFactory:
    """声音克隆器工厂"""
    
    @staticmethod
    def create(cloner_type: str = 'edge-tts', **kwargs) -> BaseVoiceCloner:
        """
        创建声音克隆器
        
        Args:
            cloner_type: 类型 ('edge-tts', 'gpt-sovits', 'openvoice')
            **kwargs: 传递给克隆器的参数
        """
        cloner_type = cloner_type.lower()
        
        if cloner_type == 'edge-tts':
            return EdgeTTSCloner(**kwargs)
        elif cloner_type == 'gpt-sovits':
            return GPTSoVITSCloner(**kwargs)
        else:
            logger.warning(f"未知类型 '{cloner_type}'，使用 edge-tts")
            return EdgeTTSCloner(**kwargs)


# 便捷函数
def synthesize_speech(text: str, 
                     output_path: str,
                     voice: str = 'xiaoxiao',
                     cloner_type: str = 'edge-tts') -> VoiceCloneResult:
    """
    快速合成语音
    
    Args:
        text: 要合成的文本
        output_path: 输出路径
        voice: 声音名称
        cloner_type: 克隆器类型
        
    Returns:
        VoiceCloneResult
    """
    cloner = VoiceClonerFactory.create(cloner_type, voice=voice)
    return cloner.synthesize(text, output_path)


def extract_audio(video_path: str, output_path: Optional[str] = None) -> str:
    """
    从视频中提取音频
    
    Args:
        video_path: 视频文件路径
        output_path: 输出路径 (可选)
        
    Returns:
        音频文件路径
    """
    cloner = BaseVoiceCloner()
    return cloner.extract_audio_from_video(video_path, output_path)


# 命令行接口
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='声音克隆工具')
    parser.add_argument('--synthesize', '-s', help='要合成的文本')
    parser.add_argument('--output', '-o', default='output.wav', help='输出文件')
    parser.add_argument('--voice', '-v', default='xiaoxiao', help='声音名称')
    parser.add_argument('--list-voices', action='store_true', help='列出可用声音')
    parser.add_argument('--extract', '-e', help='从视频提取音频')
    
    args = parser.parse_args()
    
    if args.list_voices:
        print("可用声音:")
        for name, voice_id in EdgeTTSCloner.CHINESE_VOICES.items():
            print(f"  {name}: {voice_id}")
    elif args.extract:
        output = extract_audio(args.extract, args.output)
        print(f"音频已提取: {output}")
    elif args.synthesize:
        result = synthesize_speech(args.synthesize, args.output, args.voice)
        if result.success:
            print(f"合成成功: {result.audio_path} ({result.duration:.2f}s)")
        else:
            print(f"合成失败: {result.error}")
    else:
        parser.print_help()