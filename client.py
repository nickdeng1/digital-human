#!/usr/bin/env python3
"""
Mac M1 数字人 Python 客户端
提供便捷的 API 调用接口
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

try:
    import requests
    from requests_toolbelt.multipart.encoder import MultipartEncoder
except ImportError:
    print("请安装依赖: pip install requests requests-toolbelt")
    sys.exit(1)


@dataclass
class GenerateResult:
    """生成结果"""
    success: bool
    video_url: Optional[str] = None
    audio_url: Optional[str] = None
    duration: float = 0.0
    processing_time: float = 0.0
    task_id: Optional[str] = None
    error: Optional[str] = None


class DigitalHumanClient:
    """
    数字人 API 客户端
    
    使用示例:
        client = DigitalHumanClient()
        
        # 1. 完整生成流程
        result = client.generate(
            video_path='anchor.mp4',
            text='大家好，欢迎来到我的频道',
            voice='xiaoxiao'
        )
        
        # 2. 下载视频
        if result.success:
            client.download(result.task_id, 'output.mp4')
        
        # 3. 分步流程
        # 上传视频
        video_id = client.upload_video('anchor.mp4')
        
        # 合成语音
        audio_id = client.synthesize('你好世界', voice='yunxi')
        
        # 唇形同步
        result = client.lipsync(video_id, audio_id)
    """
    
    def __init__(self, base_url: str = 'http://localhost:5000'):
        """
        初始化客户端
        
        Args:
            base_url: API 服务地址
        """
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.timeout = 300  # 5分钟超时
    
    def _check_connection(self) -> bool:
        """检查服务连接"""
        try:
            resp = self.session.get(f'{self.base_url}/health', timeout=5)
            return resp.status_code == 200
        except:
            return False
    
    def health(self) -> Dict[str, Any]:
        """健康检查"""
        resp = self.session.get(f'{self.base_url}/health', timeout=5)
        resp.raise_for_status()
        return resp.json()
    
    def list_voices(self) -> Dict[str, str]:
        """获取可用声音列表"""
        resp = self.session.get(f'{self.base_url}/api/v1/voices', timeout=5)
        resp.raise_for_status()
        return resp.json().get('voices', {})
    
    def upload_video(self, video_path: str) -> Dict[str, Any]:
        """
        上传视频
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            包含 video_id, duration 等信息的字典
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        with open(video_path, 'rb') as f:
            files = {'video': (video_path.name, f, 'video/mp4')}
            resp = self.session.post(
                f'{self.base_url}/api/v1/upload/video',
                files=files,
                timeout=self.timeout
            )
        
        resp.raise_for_status()
        return resp.json()
    
    def upload_audio(self, audio_path: str) -> Dict[str, Any]:
        """
        上传音频
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            包含 audio_id, duration 等信息的字典
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        with open(audio_path, 'rb') as f:
            files = {'audio': (audio_path.name, f, 'audio/wav')}
            resp = self.session.post(
                f'{self.base_url}/api/v1/upload/audio',
                files=files,
                timeout=self.timeout
            )
        
        resp.raise_for_status()
        return resp.json()
    
    def synthesize(self, 
                   text: str, 
                   voice: str = 'xiaoxiao',
                   output_name: Optional[str] = None) -> Dict[str, Any]:
        """
        语音合成
        
        Args:
            text: 要合成的文本
            voice: 声音名称
            output_name: 输出文件名 (可选)
            
        Returns:
            包含 audio_url, duration 等信息的字典
        """
        data = {'text': text, 'voice': voice}
        if output_name:
            data['output_name'] = output_name
        
        resp = self.session.post(
            f'{self.base_url}/api/v1/synthesize',
            json=data,
            timeout=self.timeout
        )
        
        resp.raise_for_status()
        return resp.json()
    
    def lipsync(self, 
                video_path: str,
                audio_path: str,
                engine: str = 'wav2lip') -> GenerateResult:
        """
        唇形同步
        
        Args:
            video_path: 视频文件路径
            audio_path: 音频文件路径
            engine: 引擎类型
            
        Returns:
            GenerateResult
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        with open(video_path, 'rb') as vf, open(audio_path, 'rb') as af:
            files = {
                'video': (video_path.name, vf, 'video/mp4'),
                'audio': (audio_path.name, af, 'audio/wav')
            }
            data = {'engine': engine}
            
            resp = self.session.post(
                f'{self.base_url}/api/v1/lipsync',
                files=files,
                data=data,
                timeout=self.timeout
            )
        
        result = resp.json()
        
        return GenerateResult(
            success=result.get('success', False),
            video_url=result.get('video_url'),
            duration=result.get('duration', 0),
            processing_time=result.get('processing_time', 0),
            task_id=result.get('task_id'),
            error=result.get('error')
        )
    
    def generate(self,
                 video_path: str,
                 text: str,
                 voice: str = 'xiaoxiao',
                 engine: str = 'wav2lip') -> GenerateResult:
        """
        完整生成流程：语音合成 + 唇形同步
        
        Args:
            video_path: 形象视频路径
            text: 要说的文本
            voice: 声音名称
            engine: 唇形同步引擎
            
        Returns:
            GenerateResult
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        if not text:
            raise ValueError("文本不能为空")
        
        with open(video_path, 'rb') as vf:
            files = {'video': (video_path.name, vf, 'video/mp4')}
            data = {
                'text': text,
                'voice': voice,
                'engine': engine
            }
            
            resp = self.session.post(
                f'{self.base_url}/api/v1/generate',
                files=files,
                data=data,
                timeout=self.timeout
            )
        
        result = resp.json()
        
        return GenerateResult(
            success=result.get('success', False),
            video_url=result.get('video_url'),
            audio_url=result.get('audio_url'),
            duration=result.get('duration', 0),
            processing_time=result.get('processing_time', 0),
            task_id=result.get('task_id'),
            error=result.get('error')
        )
    
    def extract_audio(self, video_path: str) -> Dict[str, Any]:
        """
        从视频中提取音频
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            包含 audio_url, audio_id 等信息的字典
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        with open(video_path, 'rb') as vf:
            files = {'video': (video_path.name, vf, 'video/mp4')}
            resp = self.session.post(
                f'{self.base_url}/api/v1/extract-audio',
                files=files,
                timeout=self.timeout
            )
        
        resp.raise_for_status()
        return resp.json()
    
    def download(self, 
                 task_id_or_url: str,
                 output_path: str,
                 is_audio: bool = False) -> str:
        """
        下载生成的文件
        
        Args:
            task_id_or_url: 任务ID或完整URL
            output_path: 输出路径
            is_audio: 是否下载音频
            
        Returns:
            输出文件路径
        """
        # 构建URL
        if task_id_or_url.startswith('http'):
            url = task_id_or_url
        elif task_id_or_url.startswith('/api/'):
            # 已经是相对路径
            url = f'{self.base_url}{task_id_or_url}'
        else:
            if is_audio:
                url = f'{self.base_url}/api/v1/download/{task_id_or_url}.wav'
            else:
                url = f'{self.base_url}/api/v1/download/{task_id_or_url}.mp4'
        
        resp = self.session.get(url, timeout=self.timeout, stream=True)
        resp.raise_for_status()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return str(output_path)
    
    def download_video(self, task_id_or_url: str, output_path: str) -> str:
        """下载视频"""
        return self.download(task_id_or_url, output_path, is_audio=False)
    
    def download_audio(self, task_id_or_url: str, output_path: str) -> str:
        """下载音频"""
        return self.download(task_id_or_url, output_path, is_audio=True)
    
    def status(self, task_id: str) -> Dict[str, Any]:
        """查询任务状态"""
        resp = self.session.get(
            f'{self.base_url}/api/v1/status/{task_id}',
            timeout=5
        )
        resp.raise_for_status()
        return resp.json()
    
    def cleanup(self, max_age_hours: int = 24) -> Dict[str, Any]:
        """清理旧文件"""
        resp = self.session.post(
            f'{self.base_url}/api/v1/cleanup',
            json={'max_age_hours': max_age_hours},
            timeout=10
        )
        resp.raise_for_status()
        return resp.json()


# ============== 命令行接口 ==============

def cmd_synthesize(args):
    """语音合成命令"""
    client = DigitalHumanClient(args.server)
    
    print(f"合成语音: {args.text}")
    print(f"声音: {args.voice}")
    
    result = client.synthesize(args.text, args.voice)
    
    if result.get('success'):
        print(f"\n✅ 合成成功!")
        print(f"  音频: {result.get('audio_url')}")
        print(f"  时长: {result.get('duration', 0):.2f}s")
        
        if args.output:
            client.download_audio(result['audio_url'], args.output)
            print(f"  已保存: {args.output}")
    else:
        print(f"\n❌ 合成失败: {result.get('error')}")


def cmd_lipsync(args):
    """唇形同步命令"""
    client = DigitalHumanClient(args.server)
    
    print(f"视频: {args.video}")
    print(f"音频: {args.audio}")
    print(f"引擎: {args.engine}")
    
    result = client.lipsync(args.video, args.audio, args.engine)
    
    if result.success:
        print(f"\n✅ 处理成功!")
        print(f"  视频: {result.video_url}")
        print(f"  时长: {result.duration:.2f}s")
        print(f"  耗时: {result.processing_time:.2f}s")
        
        if args.output:
            client.download_video(result.task_id, args.output)
            print(f"  已保存: {args.output}")
    else:
        print(f"\n❌ 处理失败: {result.error}")


def cmd_generate(args):
    """完整生成命令"""
    client = DigitalHumanClient(args.server)
    
    print(f"视频: {args.video}")
    print(f"文本: {args.text}")
    print(f"声音: {args.voice}")
    print(f"引擎: {args.engine}")
    print()
    
    start_time = time.time()
    result = client.generate(args.video, args.text, args.voice, args.engine)
    
    if result.success:
        print(f"\n✅ 生成成功!")
        print(f"  视频: {result.video_url}")
        print(f"  音频: {result.audio_url}")
        print(f"  时长: {result.duration:.2f}s")
        print(f"  耗时: {result.processing_time:.2f}s")
        
        if args.output:
            client.download_video(result.task_id, args.output)
            print(f"  已保存: {args.output}")
    else:
        print(f"\n❌ 生成失败: {result.error}")


def cmd_voices(args):
    """列出声音"""
    client = DigitalHumanClient(args.server)
    
    voices = client.list_voices()
    
    print("可用声音:")
    print()
    for name, voice_id in voices.items():
        print(f"  {name:15s} -> {voice_id}")


def cmd_extract(args):
    """提取音频"""
    client = DigitalHumanClient(args.server)
    
    print(f"视频: {args.video}")
    
    result = client.extract_audio(args.video)
    
    if result.get('success'):
        print(f"\n✅ 提取成功!")
        print(f"  音频: {result.get('audio_url')}")
        print(f"  ID: {result.get('audio_id')}")
        
        if args.output:
            client.download_audio(result['audio_id'], args.output)
            print(f"  已保存: {args.output}")
    else:
        print(f"\n❌ 提取失败: {result.get('error')}")


def cmd_health(args):
    """健康检查"""
    client = DigitalHumanClient(args.server)
    
    try:
        result = client.health()
        print("服务状态: ✅ 正常")
        print(f"设备: {result.get('device')}")
        print(f"MPS 可用: {result.get('mps_available')}")
        print(f"时间: {result.get('timestamp')}")
    except Exception as e:
        print(f"服务状态: ❌ 无法连接")
        print(f"错误: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Mac M1 数字人客户端',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 健康检查
  python client.py health

  # 列出声音
  python client.py voices

  # 语音合成
  python client.py synthesize -t "你好世界" -v xiaoxiao -o hello.wav

  # 提取音频
  python client.py extract -v anchor.mp4 -o audio.wav

  # 唇形同步
  python client.py lipsync -v anchor.mp4 -a hello.wav -o output.mp4

  # 完整生成
  python client.py generate -v anchor.mp4 -t "大家好，欢迎来到我的频道" -o output.mp4
        """
    )
    
    parser.add_argument('--server', '-s', default='http://localhost:5000',
                       help='API 服务地址 (默认: http://localhost:5000)')
    
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # health
    subparsers.add_parser('health', help='健康检查')
    
    # voices
    subparsers.add_parser('voices', help='列出可用声音')
    
    # synthesize
    syn_parser = subparsers.add_parser('synthesize', help='语音合成')
    syn_parser.add_argument('-t', '--text', required=True, help='要合成的文本')
    syn_parser.add_argument('-v', '--voice', default='xiaoxiao', help='声音名称')
    syn_parser.add_argument('-o', '--output', help='输出文件')
    
    # extract
    ext_parser = subparsers.add_parser('extract', help='从视频提取音频')
    ext_parser.add_argument('-v', '--video', required=True, help='视频文件')
    ext_parser.add_argument('-o', '--output', help='输出文件')
    
    # lipsync
    lip_parser = subparsers.add_parser('lipsync', help='唇形同步')
    lip_parser.add_argument('-v', '--video', required=True, help='视频文件')
    lip_parser.add_argument('-a', '--audio', required=True, help='音频文件')
    lip_parser.add_argument('-e', '--engine', default='wav2lip', help='引擎')
    lip_parser.add_argument('-o', '--output', help='输出文件')
    
    # generate
    gen_parser = subparsers.add_parser('generate', help='完整生成')
    gen_parser.add_argument('-v', '--video', required=True, help='形象视频')
    gen_parser.add_argument('-t', '--text', required=True, help='文本')
    gen_parser.add_argument('--voice', default='xiaoxiao', help='声音')
    gen_parser.add_argument('-e', '--engine', default='wav2lip', help='引擎')
    gen_parser.add_argument('-o', '--output', help='输出文件')
    
    args = parser.parse_args()
    
    if args.command == 'health':
        cmd_health(args)
    elif args.command == 'voices':
        cmd_voices(args)
    elif args.command == 'synthesize':
        cmd_synthesize(args)
    elif args.command == 'extract':
        cmd_extract(args)
    elif args.command == 'lipsync':
        cmd_lipsync(args)
    elif args.command == 'generate':
        cmd_generate(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()