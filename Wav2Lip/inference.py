#!/usr/bin/env python3
"""
Wav2Lip inference.py - 修复版
修复内容:
1. PyTorch 2.6+ 兼容性 (weights_only=False)
2. 绝对路径支持
3. MPS 设备支持
"""

import os
import sys
import cv2
import argparse
import subprocess
import platform
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

# 添加项目路径
script_dir = Path(__file__).parent
sys.path.append(str(script_dir))

from models import wav2lip
import audio

# 设置设备
if torch.backends.mps.is_available():
    device = 'mps'
elif torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'
print(f'Using {device} for inference.')

# 全局变量：临时视频路径
temp_video = str(script_dir / 'temp' / 'result.avi')


def _load(checkpoint_path):
    """加载模型检查点 - PyTorch 2.6+ 兼容"""
    try:
        # 尝试作为普通 checkpoint 加载
        if device == 'cuda':
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        else:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        return checkpoint
    except Exception as e:
        print(f"torch.load failed: {e}")
        # 尝试作为 TorchScript 加载
        return torch.jit.load(checkpoint_path, map_location='cpu')


def load_model(path):
    """加载 Wav2Lip 模型"""
    print(f"Load checkpoint from: {path}")
    checkpoint = _load(path)
    
    # Handle TorchScript model
    if isinstance(checkpoint, torch.jit.ScriptModule):
        print("Loaded TorchScript model directly")
        return checkpoint.to(device).eval()
    
    # Handle regular checkpoint
    model = wav2lip.Wav2Lip()
    s = checkpoint.get("state_dict", checkpoint)
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)
    model = model.to(device)
    return model.eval()


mel_step_size = 16


def face_detect(images):
    """人脸检测"""
    from face_detection import FaceAlignment, LandmarksType
    detector = FaceAlignment(LandmarksType._2D, flip_input=False, device=device)
    
    batch_size = args.face_det_batch_size
    
    while 1:
        predictions = []
        try:
            for i in tqdm(range(0, len(images), batch_size)):
                predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))
        except RuntimeError:
            if batch_size == 1:
                raise RuntimeError('Face detection failed!')
            batch_size //= 2
            print(f'Reducing face detection batch size to {batch_size}')
            continue
        break

    results = []
    pady1, pady2, padx1, padx2 = args.pads
    for rect, image in zip(predictions, images):
        if rect is None:
            raise ValueError('Face not detected!')
        # rect is already a tuple (x1, y1, x2, y2) from get_detections_for_batch
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            x1, y1, x2, y2 = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        else:
            rect = np.array(rect).flatten()
            x1, y1, x2, y2 = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        
        # Apply padding
        y1 = max(0, y1 - pady1)
        y2 = min(image.shape[0], y2 + pady2)
        x1 = max(0, x1 - padx1)
        x2 = min(image.shape[1], x2 + padx2)
        
        results.append([x1, y1, x2, y2])

    boxes = np.array(results)
    if not args.nosmooth:
        boxes = get_smoothened_boxes(boxes, T=5)
    results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

    return results


def get_smoothened_boxes(boxes, T):
    for i in range(len(boxes)):
        if i + T > len(boxes):
            window = boxes[len(boxes) - T:]
        else:
            window = boxes[i: i + T]
        boxes[i] = np.mean(window, axis=0)
    return boxes


def datagen(frames, mels):
    img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    for i, m in enumerate(mels):
        idx = 0 if args.static else i % len(frames)
        frame_to_save = frames[idx].copy()
        face, coords = face_detect([frame_to_save])[0]

        face = cv2.resize(face, (args.img_size, args.img_size))

        img_batch.append(face)
        mel_batch.append(m)
        frame_batch.append(frame_to_save)
        coords_batch.append(coords)

        if len(img_batch) >= args.wav2lip_batch_size:
            img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

            img_masked = img_batch.copy()
            img_masked[:, args.img_size // 2:] = 0

            img_batch = np.concatenate((img_batch, img_masked), axis=3) / 255.
            mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

            yield img_batch, mel_batch, frame_batch, coords_batch
            img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

    if len(img_batch) > 0:
        img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

        img_masked = img_batch.copy()
        img_masked[:, args.img_size // 2:] = 0

        img_batch = np.concatenate((img_batch, img_masked), axis=3) / 255.
        mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

        yield img_batch, mel_batch, frame_batch, coords_batch


parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')
parser.add_argument('--checkpoint_path', type=str, help='Name of saved checkpoint to load weights from', required=True)
parser.add_argument('--face', type=str, help='Filepath of video/image that contains faces to use', required=True)
parser.add_argument('--audio', type=str, help='Filepath of video/audio file to use as raw audio source', required=True)
parser.add_argument('--outfile', type=str, help='Video path to save result. Default: data/output/result.mp4', default='data/output/result.mp4')
parser.add_argument('--static', type=bool, help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', default=25., required=False)
parser.add_argument('--pads', nargs='+', type=int, default=[0, 10, 0, 0], help='Padding (top, bottom, left, right)')
parser.add_argument('--face_det_batch_size', type=int, help='Batch size for face detection', default=16)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s)', default=128)
parser.add_argument('--img_size', type=int, default=96, help='Image size for face input')
parser.add_argument('--resize_factor', default=1, type=int, help='Reduce the resolution by this factor. Sometimes, best results are obtained at 480p or 720p')
parser.add_argument('--crop', nargs='+', type=int, default=[0, -1, 0, -1], help='Crop video to a smaller region (top, bottom, left, right)')
parser.add_argument('--box', nargs='+', type=int, default=[-1, -1, -1, -1], help='Specify a constant bounding box for the face, -1 to do automatic face detection')
parser.add_argument('--rotate', default=False, action='store_true', help='Sometimes videos taken from a phone can be flipped 90deg. If true, will flip video right by 90deg')
parser.add_argument('--nosmooth', default=False, action='store_true', help='Prevent smoothing face detections over a short window')
args = parser.parse_args()

if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
    args.static = True


def main():
    global temp_video
    
    if not os.path.isfile(args.face):
        raise ValueError('--face argument must be a valid path to video/image file')

    # 读取视频帧
    if args.face.split('.')[-1] in ['jpg', 'png', 'jpeg']:
        full_frames = [cv2.imread(args.face)]
        fps = args.fps
    else:
        video_stream = cv2.VideoCapture(args.face)
        fps = video_stream.get(cv2.CAP_PROP_FPS)

        print('Reading video frames...')
        full_frames = []
        while 1:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break
            if args.resize_factor > 1:
                frame = cv2.resize(frame, (frame.shape[1] // args.resize_factor, frame.shape[0] // args.resize_factor))

            if args.rotate:
                frame = cv2.rotate(frame, cv2.cv2.ROTATE_90_CLOCKWISE)

            y1, y2, x1, x2 = args.crop
            if x2 == -1:
                x2 = frame.shape[1]
            if y2 == -1:
                y2 = frame.shape[0]

            frame = frame[y1:y2, x1:x2]

            full_frames.append(frame)

    print(f"Number of frames available for inference: {len(full_frames)}")

    # 处理音频
    if not os.path.isfile(args.audio):
        raise ValueError('--audio argument must be a valid path to audio file')

    wav = audio.load_wav(args.audio, 16000)
    mel = audio.melspectrogram(wav)
    print(mel.shape)

    if np.isnan(mel).any():
        raise ValueError('Mel contains NaN values')

    mel_chunks = []
    mel_idx_multiplier = 80. / fps
    i = 0
    while 1:
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
            break
        mel_chunks.append(mel[:, start_idx: start_idx + mel_step_size])
        i += 1

    print(f"Length of mel chunks: {len(mel_chunks)}")

    full_frames = full_frames[:len(mel_chunks)]

    # 创建临时目录
    temp_dir = script_dir / 'temp'
    temp_dir.mkdir(exist_ok=True)
    temp_video = str(temp_dir / 'result.avi')

    batch_size = args.wav2lip_batch_size
    gen = datagen(full_frames.copy(), mel_chunks)

    for i, (img_batch, mel_batch, frames, coords) in enumerate(tqdm(gen,
                                            total=int(np.ceil(float(len(mel_chunks)) / batch_size)))):
        if i == 0:
            model = load_model(args.checkpoint_path)
            print("Model loaded")

            frame_h, frame_w = full_frames[0].shape[:-1]
            out = cv2.VideoWriter(temp_video,
                                   cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))

        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = model(mel_batch, img_batch)

        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.

        for p, f, c in zip(pred, frames, coords):
            y1, y2, x1, x2 = c
            p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
            f[y1:y2, x1:x2] = p
            out.write(f)

    out.release()

    # 使用 ffmpeg 合成最终视频
    # 确保 outfile 目录存在
    outfile_path = Path(args.outfile)
    if not outfile_path.is_absolute():
        outfile_path = Path.cwd() / outfile_path
    outfile_path.parent.mkdir(parents=True, exist_ok=True)

    # 查找 ffmpeg
    import shutil
    ffmpeg_exe = shutil.which('ffmpeg')
    if not ffmpeg_exe:
        # 尝试常见路径
        for p in [os.path.expanduser('~/bin/ffmpeg'), '/usr/local/bin/ffmpeg', '/opt/homebrew/bin/ffmpeg']:
            if os.path.isfile(p):
                ffmpeg_exe = p
                break
    if not ffmpeg_exe:
        ffmpeg_exe = 'ffmpeg'

    # 确保 audio 路径是绝对路径
    audio_path = Path(args.audio)
    if not audio_path.is_absolute():
        audio_path = Path.cwd() / audio_path

    command = f'{ffmpeg_exe} -y -i {audio_path} -i {temp_video} -strict -2 -q:v 1 {outfile_path}'
    print(f"Running: {command}")
    result = subprocess.call(command, shell=platform.system() != 'Windows')

    # 清理临时文件
    if os.path.exists(temp_video):
        os.remove(temp_video)

    if result == 0 and outfile_path.exists():
        print(f"Output saved to: {outfile_path}")
    else:
        print(f"Warning: ffmpeg may have failed. Output may not be created.")


if __name__ == '__main__':
    main()