#!/usr/bin/env python3
"""
Mac M1 环境验证脚本
检测 MPS 支持、依赖安装情况
"""

import sys
import subprocess
import importlib
from pathlib import Path


def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"🐍 Python 版本: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and 9 <= version.minor <= 11:
        print("   ✅ Python 版本符合要求 (3.9-3.11)")
        return True
    else:
        print("   ⚠️ 建议使用 Python 3.9-3.11")
        return False


def check_mps():
    """检查 MPS (Metal Performance Shaders) 支持"""
    print("\n🔍 检查 MPS 支持...")
    
    try:
        import torch
        print(f"   PyTorch 版本: {torch.__version__}")
        
        if hasattr(torch.backends, 'mps'):
            available = torch.backends.mps.is_available()
            built = torch.backends.mps.is_built()
            
            print(f"   MPS 可用: {'✅' if available else '❌'}")
            print(f"   MPS 构建: {'✅' if built else '❌'}")
            
            if available and built:
                # 测试 MPS 张量操作
                try:
                    x = torch.randn(3, 3).to('mps')
                    y = x @ x.T
                    print("   MPS 张量测试: ✅ 通过")
                    return True
                except Exception as e:
                    print(f"   MPS 张量测试: ❌ 失败 ({e})")
                    return False
            else:
                print("   ⚠️ MPS 不可用，将使用 CPU")
                return False
        else:
            print("   ❌ PyTorch 版本不支持 MPS")
            return False
            
    except ImportError:
        print("   ❌ PyTorch 未安装")
        return False


def check_dependencies():
    """检查依赖包"""
    print("\n🔍 检查依赖包...")
    
    required = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'torchaudio': 'TorchAudio',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'librosa': 'Librosa',
        'flask': 'Flask',
        'edge_tts': 'Edge-TTS',
        'tqdm': 'TQDM',
    }
    
    optional = {
        'gfpgan': 'GFPGAN (人脸增强)',
        'basicsr': 'BasicSR (GFPGAN依赖)',
        'realesrgan': 'RealESRGAN',
    }
    
    results = {'required': {}, 'optional': {}}
    
    for module, name in required.items():
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, '__version__', 'unknown')
            print(f"   ✅ {name}: {version}")
            results['required'][name] = True
        except ImportError:
            print(f"   ❌ {name}: 未安装")
            results['required'][name] = False
    
    print("\n   可选依赖:")
    for module, name in optional.items():
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, '__version__', 'unknown')
            print(f"   ✅ {name}: {version}")
            results['optional'][name] = True
        except ImportError:
            print(f"   ⚪ {name}: 未安装 (可选)")
            results['optional'][name] = False
    
    return results


def check_ffmpeg():
    """检查 FFmpeg"""
    print("\n🔍 检查 FFmpeg...")
    
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        version_line = result.stdout.split('\n')[0]
        print(f"   ✅ {version_line}")
        return True
    except FileNotFoundError:
        print("   ❌ FFmpeg 未安装")
        print("   安装命令: brew install ffmpeg")
        return False


def check_conda():
    """检查 Conda 环境"""
    print("\n🔍 检查 Conda...")
    
    try:
        result = subprocess.run(['conda', '--version'], capture_output=True, text=True)
        print(f"   ✅ {result.stdout.strip()}")
        
        # 检查当前环境
        env = subprocess.run(['conda', 'info', '--envs'], capture_output=True, text=True)
        current = [line for line in env.stdout.split('\n') if '*' in line]
        if current:
            print(f"   当前环境: {current[0].split()[0]}")
        return True
    except FileNotFoundError:
        print("   ⚪ Conda 未安装 (可选)")
        return False


def check_disk_space():
    """检查磁盘空间"""
    print("\n🔍 检查磁盘空间...")
    
    try:
        result = subprocess.run(['df', '-h', '/'], capture_output=True, text=True)
        lines = result.stdout.split('\n')
        if len(lines) >= 2:
            parts = lines[1].split()
            print(f"   可用空间: {parts[3]} / {parts[1]}")
            return True
    except:
        pass
    return False


def check_memory():
    """检查内存"""
    print("\n🔍 检查系统内存...")
    
    try:
        result = subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True)
        mem_bytes = int(result.stdout.strip())
        mem_gb = mem_bytes / (1024 ** 3)
        print(f"   总内存: {mem_gb:.1f} GB")
        
        if mem_gb >= 16:
            print("   ✅ 内存充足")
            return True
        else:
            print("   ⚠️ 建议至少 16GB 内存")
            return False
    except:
        return False


def check_gpu():
    """检查 GPU 信息"""
    print("\n🔍 检查 GPU...")
    
    try:
        result = subprocess.run(['system_profiler', 'SPDisplaysDataType'], 
                              capture_output=True, text=True)
        
        if 'M1' in result.stdout or 'M2' in result.stdout or 'M3' in result.stdout:
            print("   ✅ Apple Silicon GPU")
            # 提取 GPU 名称
            for line in result.stdout.split('\n'):
                if 'Chipset' in line or 'Model' in line:
                    print(f"   {line.strip()}")
            return True
        else:
            print("   ⚠️ 未检测到 Apple Silicon GPU")
            return False
    except:
        return False


def check_model_files():
    """检查模型文件"""
    print("\n🔍 检查模型文件...")
    
    project_root = Path(__file__).parent
    checkpoints = project_root / 'checkpoints'
    
    wav2lip_models = ['wav2lip_gan.pth', 'wav2lip.pth']
    gpt_sovits_models = ['s2D488k.pth', 's2G488k.pth']
    
    print("   Wav2Lip 模型:")
    for model in wav2lip_models:
        path = checkpoints / model
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"      ✅ {model} ({size_mb:.1f} MB)")
        else:
            print(f"      ❌ {model} - 未找到")
    
    print("   GPT-SoVITS 模型:")
    for model in gpt_sovits_models:
        path = checkpoints / model
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"      ✅ {model} ({size_mb:.1f} MB)")
        else:
            print(f"      ❌ {model} - 未找到")
    
    print("\n   📥 模型下载地址:")
    print("   Wav2Lip: https://github.com/Rudrabha/Wav2Lip#getting-the-weights")
    print("   GPT-SoVITS: https://huggingface.co/lj1995/GPT-SoVITS")


def print_summary(results):
    """打印总结"""
    print("\n" + "=" * 60)
    print("📋 环境检查总结")
    print("=" * 60)
    
    all_required_ok = all(results['required'].values())
    
    if all_required_ok:
        print("✅ 所有必需依赖已安装")
        print("\n🚀 可以开始使用:")
        print("   python server.py")
    else:
        print("⚠️ 部分必需依赖未安装")
        missing = [k for k, v in results['required'].items() if not v]
        print(f"\n缺少: {', '.join(missing)}")
        print("\n📦 安装命令:")
        print("   pip install -r requirements.txt")


def main():
    print("=" * 60)
    print("🍎 Mac M1 数字人环境检查")
    print("=" * 60)
    
    check_python_version()
    check_conda()
    check_memory()
    check_disk_space()
    check_gpu()
    mps_ok = check_mps()
    ffmpeg_ok = check_ffmpeg()
    results = check_dependencies()
    check_model_files()
    
    print_summary(results)
    
    return 0 if mps_ok and ffmpeg_ok else 1


if __name__ == '__main__':
    sys.exit(main())