#!/usr/bin/env python3
"""
Mac M1 数字人 API 服务
提供声音克隆、语音合成、唇形同步的 REST API 接口
"""

import os
import sys

# 设置 FFmpeg 路径 (优先使用系统安装的 FFmpeg)
ffmpeg_paths = [
    os.path.expanduser('~/bin/ffmpeg'),  # 用户安装
    '/usr/local/bin/ffmpeg',  # Homebrew
    '/opt/homebrew/bin/ffmpeg',  # Apple Silicon Homebrew
]

for ffmpeg_path in ffmpeg_paths:
    if os.path.isfile(ffmpeg_path):
        os.environ['FFMPEG_BINARY'] = ffmpeg_path
        ffmpeg_dir = os.path.dirname(ffmpeg_path)
        if ffmpeg_dir not in os.environ.get('PATH', ''):
            os.environ['PATH'] = ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
        print(f"使用 FFmpeg: {ffmpeg_path}")
        break
else:
    # 回退到 imageio-ffmpeg
    try:
        import imageio_ffmpeg
        os.environ['FFMPEG_BINARY'] = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
        if ffmpeg_dir not in os.environ.get('PATH', ''):
            os.environ['PATH'] = ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
        print(f"使用 imageio-ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")
    except ImportError:
        print("警告: 未找到 FFmpeg")

import time
import uuid
import json
import logging
import asyncio
import threading
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from queue import Queue

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/server.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

# Flask 相关
try:
    from flask import Flask, request, jsonify, send_file, Response
    from flask_cors import CORS
    from werkzeug.utils import secure_filename
except ImportError:
    logger.error("Flask 未安装，请运行: pip install flask flask-cors")
    sys.exit(1)

# 项目目录
PROJECT_DIR = Path(__file__).parent
UPLOAD_DIR = PROJECT_DIR / 'data' / 'uploads'
OUTPUT_DIR = PROJECT_DIR / 'data' / 'output'
ANCHOR_DIR = PROJECT_DIR / 'data' / 'anchor'
AUDIO_DIR = PROJECT_DIR / 'data' / 'audio'
MODELS_DIR = PROJECT_DIR / 'checkpoints'
LOGS_DIR = PROJECT_DIR / 'logs'

# 创建目录
for d in [UPLOAD_DIR, OUTPUT_DIR, ANCHOR_DIR, AUDIO_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 允许的文件扩展名
ALLOWED_VIDEO = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
ALLOWED_AUDIO = {'.wav', '.mp3', '.m4a', '.flac', '.ogg'}

# Flask 应用
app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# 全局模块实例 (延迟加载)
_voice_cloner = None
_lip_sync = None

# 任务队列
task_queue = Queue()
task_results: Dict[str, Dict[str, Any]] = {}


def get_voice_cloner():
    """获取声音克隆器实例"""
    global _voice_cloner
    if _voice_cloner is None:
        from voice_cloner import VoiceClonerFactory
        _voice_cloner = VoiceClonerFactory.create('edge-tts')
    return _voice_cloner


def get_lip_sync():
    """获取唇形同步引擎"""
    global _lip_sync
    if _lip_sync is None:
        from lip_sync import LipSyncPipeline
        _lip_sync = LipSyncPipeline(engine='wav2lip')
    return _lip_sync


def allowed_file(filename: str, allowed_set: set) -> bool:
    """检查文件扩展名"""
    return Path(filename).suffix.lower() in allowed_set


def generate_task_id() -> str:
    """生成任务ID"""
    return datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]


def cleanup_old_files(directory: Path, max_age_hours: int = 24):
    """清理旧文件"""
    now = time.time()
    max_age_seconds = max_age_hours * 3600
    
    for file in directory.iterdir():
        if file.is_file() and (now - file.stat().st_mtime) > max_age_seconds:
            try:
                file.unlink()
                logger.info(f"已清理旧文件: {file}")
            except Exception as e:
                logger.error(f"清理文件失败: {e}")


# ============== API 路由 ==============

@app.route('/')
def index():
    """API 首页"""
    return jsonify({
        'name': 'Mac M1 数字人 API',
        'version': '1.0.0',
        'endpoints': {
            'GET /health': '健康检查',
            'POST /api/v1/synthesize': '语音合成',
            'POST /api/v1/lipsync': '唇形同步',
            'POST /api/v1/generate': '完整生成（语音+唇形同步）',
            'POST /api/v1/upload/video': '上传视频',
            'POST /api/v1/upload/audio': '上传音频',
            'GET /api/v1/download/<task_id>': '下载结果',
            'GET /api/v1/status/<task_id>': '查询任务状态',
            'GET /api/v1/voices': '获取可用声音列表'
        }
    })


@app.route('/health')
def health():
    """健康检查"""
    try:
        import torch
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        mps_available = torch.backends.mps.is_available()
    except:
        device = 'unknown'
        mps_available = False
    
    return jsonify({
        'status': 'ok',
        'device': device,
        'mps_available': mps_available,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/v1/voices')
def list_voices():
    """获取可用声音列表"""
    from voice_cloner import EdgeTTSCloner
    return jsonify({
        'voices': EdgeTTSCloner.CHINESE_VOICES
    })


@app.route('/api/v1/synthesize', methods=['POST'])
def synthesize():
    """
    语音合成
    
    JSON Body:
        - text: 要合成的文本 (必填)
        - voice: 声音名称 (默认: xiaoxiao)
        - output_name: 输出文件名 (可选)
    
    Returns:
        - audio_url: 音频下载地址
        - duration: 音频时长
    """
    data = request.get_json() or {}
    
    text = data.get('text', '')
    voice = data.get('voice', 'xiaoxiao')
    output_name = data.get('output_name', generate_task_id())
    
    if not text:
        return jsonify({'error': '缺少文本内容'}), 400
    
    # 限制文本长度
    if len(text) > 5000:
        return jsonify({'error': '文本过长，最多支持 5000 字符'}), 400
    
    output_path = AUDIO_DIR / f'{output_name}.wav'
    
    try:
        cloner = get_voice_cloner()
        result = cloner.synthesize(text, str(output_path), voice=voice)
        
        if result.success:
            return jsonify({
                'success': True,
                'audio_url': f'/api/v1/download/{output_name}.wav',
                'duration': result.duration
            })
        else:
            return jsonify({'error': result.error}), 500
            
    except Exception as e:
        logger.exception(f"语音合成失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/lipsync', methods=['POST'])
def lipsync():
    """
    唇形同步
    
    Form Data:
        - video: 视频文件 (必填)
        - audio: 音频文件 (必填，如果已有 audio_id 可省略)
        - audio_id: 已上传的音频ID (可选)
        - engine: 引擎类型 (默认: wav2lip)
    
    Returns:
        - video_url: 视频下载地址
        - duration: 视频时长
    """
    task_id = generate_task_id()
    
    # 检查视频文件
    if 'video' not in request.files:
        return jsonify({'error': '缺少视频文件'}), 400
    
    video_file = request.files['video']
    if not video_file.filename:
        return jsonify({'error': '无效的视频文件'}), 400
    
    if not allowed_file(video_file.filename, ALLOWED_VIDEO):
        return jsonify({'error': '不支持的视频格式'}), 400
    
    # 保存视频
    video_name = secure_filename(video_file.filename)
    video_path = UPLOAD_DIR / f'{task_id}_{video_name}'
    video_file.save(video_path)
    
    # 获取音频
    audio_path = None
    if 'audio' in request.files and request.files['audio'].filename:
        audio_file = request.files['audio']
        audio_name = secure_filename(audio_file.filename)
        audio_path = UPLOAD_DIR / f'{task_id}_{audio_name}'
        audio_file.save(audio_path)
    elif 'audio_id' in request.form:
        audio_id = request.form['audio_id']
        potential_audio = AUDIO_DIR / f'{audio_id}.wav'
        if potential_audio.exists():
            audio_path = potential_audio
        else:
            return jsonify({'error': '音频ID不存在'}), 400
    else:
        return jsonify({'error': '缺少音频文件或音频ID'}), 400
    
    # 获取引擎类型
    engine = request.form.get('engine', 'wav2lip')
    
    # 输出路径
    output_path = OUTPUT_DIR / f'{task_id}.mp4'
    
    try:
        from lip_sync import LipSyncPipeline
        pipeline = LipSyncPipeline(engine=engine)
        result = pipeline.process(str(video_path), str(audio_path), str(output_path))
        
        # 清理上传的临时文件
        if video_path.exists() and video_path.parent == UPLOAD_DIR:
            video_path.unlink()
        if audio_path and audio_path.exists() and audio_path.parent == UPLOAD_DIR:
            audio_path.unlink()
        
        if result.success:
            return jsonify({
                'success': True,
                'task_id': task_id,
                'video_url': f'/api/v1/download/{task_id}.mp4',
                'duration': result.duration,
                'processing_time': result.processing_time
            })
        else:
            return jsonify({'error': result.error}), 500
            
    except Exception as e:
        logger.exception(f"唇形同步失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/generate', methods=['POST'])
def generate():
    """
    完整生成流程：语音合成 + 唇形同步
    
    Form Data:
        - video: 形象视频 (必填)
        - text: 要说的文本 (必填)
        - voice: 声音名称 (可选，默认 xiaoxiao)
        - engine: 唇形同步引擎 (可选，默认 wav2lip)
    
    Returns:
        - video_url: 视频下载地址
        - duration: 视频时长
        - processing_time: 处理时间
    """
    start_time = time.time()
    task_id = generate_task_id()
    
    # 检查必要参数
    if 'video' not in request.files:
        return jsonify({'error': '缺少视频文件'}), 400
    
    video_file = request.files['video']
    text = request.form.get('text', '')
    
    if not video_file.filename:
        return jsonify({'error': '无效的视频文件'}), 400
    
    if not text:
        return jsonify({'error': '缺少文本内容'}), 400
    
    if not allowed_file(video_file.filename, ALLOWED_VIDEO):
        return jsonify({'error': '不支持的视频格式'}), 400
    
    # 保存视频
    video_name = secure_filename(video_file.filename)
    video_path = UPLOAD_DIR / f'{task_id}_{video_name}'
    video_file.save(video_path)
    
    # 获取参数
    voice = request.form.get('voice', 'xiaoxiao')
    engine = request.form.get('engine', 'wav2lip')
    
    # 路径
    audio_path = AUDIO_DIR / f'{task_id}.wav'
    output_path = OUTPUT_DIR / f'{task_id}.mp4'
    
    try:
        # 1. 语音合成
        logger.info(f"[{task_id}] 开始语音合成...")
        cloner = get_voice_cloner()
        synth_result = cloner.synthesize(text, str(audio_path), voice=voice)
        
        if not synth_result.success:
            return jsonify({'error': f'语音合成失败: {synth_result.error}'}), 500
        
        logger.info(f"[{task_id}] 语音合成完成: {synth_result.duration:.2f}s")
        
        # 2. 唇形同步
        logger.info(f"[{task_id}] 开始唇形同步...")
        from lip_sync import LipSyncPipeline
        pipeline = LipSyncPipeline(engine=engine)
        sync_result = pipeline.process(str(video_path), str(audio_path), str(output_path))
        
        # 清理临时文件
        if video_path.exists():
            video_path.unlink()
        # 保留音频文件供下载
        
        if not sync_result.success:
            return jsonify({'error': f'唇形同步失败: {sync_result.error}'}), 500
        
        processing_time = time.time() - start_time
        logger.info(f"[{task_id}] 完成! 耗时: {processing_time:.2f}s")
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'video_url': f'/api/v1/download/{task_id}.mp4',
            'audio_url': f'/api/v1/download/{task_id}.wav',
            'duration': sync_result.duration,
            'audio_duration': synth_result.duration,
            'processing_time': round(processing_time, 2)
        })
        
    except Exception as e:
        logger.exception(f"[{task_id}] 生成失败: {e}")
        # 清理
        if video_path.exists():
            video_path.unlink()
        if audio_path.exists():
            audio_path.unlink()
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/upload/video', methods=['POST'])
def upload_video():
    """
    上传视频 (可重复使用)
    
    Form Data:
        - video: 视频文件
    
    Returns:
        - video_id: 视频ID
        - duration: 视频时长
    """
    if 'video' not in request.files:
        return jsonify({'error': '缺少视频文件'}), 400
    
    video_file = request.files['video']
    if not video_file.filename:
        return jsonify({'error': '无效的视频文件'}), 400
    
    if not allowed_file(video_file.filename, ALLOWED_VIDEO):
        return jsonify({'error': '不支持的视频格式'}), 400
    
    video_id = generate_task_id()
    video_name = secure_filename(video_file.filename)
    video_path = ANCHOR_DIR / f'{video_id}_{video_name}'
    video_file.save(video_path)
    
    # 获取视频信息
    from lip_sync import BaseLipSync
    sync = BaseLipSync()
    info = sync.get_video_info(str(video_path))
    
    return jsonify({
        'success': True,
        'video_id': video_id,
        'filename': video_name,
        'duration': info['duration'],
        'fps': info['fps'],
        'resolution': [info['width'], info['height']]
    })


@app.route('/api/v1/upload/audio', methods=['POST'])
def upload_audio():
    """
    上传音频 (可重复使用)
    
    Form Data:
        - audio: 音频文件
    
    Returns:
        - audio_id: 音频ID
        - duration: 音频时长
    """
    if 'audio' not in request.files:
        return jsonify({'error': '缺少音频文件'}), 400
    
    audio_file = request.files['audio']
    if not audio_file.filename:
        return jsonify({'error': '无效的音频文件'}), 400
    
    if not allowed_file(audio_file.filename, ALLOWED_AUDIO):
        return jsonify({'error': '不支持的音频格式'}), 400
    
    audio_id = generate_task_id()
    audio_name = secure_filename(audio_file.filename)
    audio_path = AUDIO_DIR / f'{audio_id}.wav'
    audio_file.save(audio_path)
    
    # 获取音频时长
    from voice_cloner import BaseVoiceCloner
    cloner = BaseVoiceCloner()
    duration = cloner.get_audio_duration(str(audio_path)) if hasattr(cloner, 'get_audio_duration') else 0
    
    return jsonify({
        'success': True,
        'audio_id': audio_id,
        'filename': audio_name,
        'duration': duration
    })


@app.route('/api/v1/download/<filename>')
def download(filename):
    """下载生成的文件"""
    # 检查不同目录
    for directory in [OUTPUT_DIR, AUDIO_DIR, ANCHOR_DIR, UPLOAD_DIR]:
        file_path = directory / filename
        if file_path.exists():
            return send_file(
                file_path,
                as_attachment=True,
                download_name=filename
            )
    
    return jsonify({'error': '文件不存在'}), 404


@app.route('/api/v1/status/<task_id>')
def status(task_id):
    """查询任务状态"""
    if task_id in task_results:
        return jsonify(task_results[task_id])
    
    # 检查输出文件是否存在
    output_video = OUTPUT_DIR / f'{task_id}.mp4'
    output_audio = AUDIO_DIR / f'{task_id}.wav'
    
    if output_video.exists():
        from lip_sync import BaseLipSync
        sync = BaseLipSync()
        info = sync.get_video_info(str(output_video))
        
        return jsonify({
            'status': 'completed',
            'video_url': f'/api/v1/download/{task_id}.mp4',
            'duration': info['duration']
        })
    
    return jsonify({
        'status': 'unknown',
        'task_id': task_id
    })


@app.route('/api/v1/extract-audio', methods=['POST'])
def extract_audio():
    """
    从视频中提取音频
    
    Form Data:
        - video: 视频文件
    
    Returns:
        - audio_url: 音频下载地址
    """
    if 'video' not in request.files:
        return jsonify({'error': '缺少视频文件'}), 400
    
    video_file = request.files['video']
    if not video_file.filename:
        return jsonify({'error': '无效的视频文件'}), 400
    
    task_id = generate_task_id()
    video_name = secure_filename(video_file.filename)
    video_path = UPLOAD_DIR / f'{task_id}_{video_name}'
    video_file.save(video_path)
    
    audio_path = AUDIO_DIR / f'{task_id}.wav'
    
    try:
        from voice_cloner import extract_audio
        result_path = extract_audio(str(video_path), str(audio_path))
        
        # 清理视频
        video_path.unlink()
        
        return jsonify({
            'success': True,
            'audio_url': f'/api/v1/download/{task_id}.wav',
            'audio_id': task_id
        })
    except Exception as e:
        logger.exception(f"音频提取失败: {e}")
        if video_path.exists():
            video_path.unlink()
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/cleanup', methods=['POST'])
def cleanup():
    """
    清理旧文件
    
    JSON Body:
        - max_age_hours: 最大保留时间 (小时，默认 24)
    """
    max_age = request.get_json().get('max_age_hours', 24) if request.is_json else 24
    
    cleanup_old_files(UPLOAD_DIR, max_age)
    cleanup_old_files(OUTPUT_DIR, max_age)
    cleanup_old_files(AUDIO_DIR, max_age)
    
    return jsonify({
        'success': True,
        'message': f'已清理 {max_age} 小时前的文件'
    })


# ============== 错误处理 ==============

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': '文件过大，最大支持 500MB'}), 413


@app.errorhandler(500)
def internal_error(error):
    logger.exception(f"服务器错误: {error}")
    return jsonify({'error': '服务器内部错误'}), 500


# ============== 主函数 ==============

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Mac M1 数字人 API 服务')
    parser.add_argument('--host', default='0.0.0.0', help='监听地址')
    parser.add_argument('--port', type=int, default=5000, help='监听端口')
    parser.add_argument('--debug', action='store_true', help='调试模式')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Mac M1 数字人 API 服务")
    print("=" * 60)
    print(f"  上传目录: {UPLOAD_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  模型目录: {MODELS_DIR}")
    print(f"  日志目录: {LOGS_DIR}")
    print("=" * 60)
    print(f"  服务地址: http://{args.host}:{args.port}")
    print(f"  API 文档: http://{args.host}:{args.port}/")
    print("=" * 60)
    
    # 启动时清理旧文件
    cleanup_old_files(UPLOAD_DIR, 24)
    cleanup_old_files(OUTPUT_DIR, 24)
    
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        threaded=True
    )


if __name__ == '__main__':
    main()