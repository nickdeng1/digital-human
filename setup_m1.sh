#!/bin/bash
#
# Mac M1 数字人项目一键部署脚本
# 支持自动安装依赖、下载模型、配置环境
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR="$PROJECT_DIR/checkpoints"
DATA_DIR="$PROJECT_DIR/data"

# 打印函数
print_header() {
    echo -e "\n${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}\n"
}

print_step() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

# 检查命令是否存在
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# 检测是否为 Apple Silicon
check_apple_silicon() {
    if [[ $(uname -m) == "arm64" ]]; then
        print_step "检测到 Apple Silicon (ARM64)"
        return 0
    else
        print_warning "未检测到 Apple Silicon，部分功能可能不可用"
        return 1
    fi
}

# 检查并安装 Homebrew
setup_homebrew() {
    print_header "检查 Homebrew"
    
    if command_exists brew; then
        print_step "Homebrew 已安装"
        brew --version
    else
        print_warning "Homebrew 未安装，正在安装..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        
        # 添加到 PATH
        if [[ -f /opt/homebrew/bin/brew ]]; then
            eval "$(/opt/homebrew/bin/brew shellenv)"
        fi
    fi
}

# 检查并安装 Conda
setup_conda() {
    print_header "检查 Conda"
    
    if command_exists conda; then
        print_step "Conda 已安装"
        conda --version
    else
        print_warning "Conda 未安装"
        echo "请手动安装 Miniforge 或 Miniconda:"
        echo "  下载: https://github.com/conda-forge/miniforge/releases"
        echo "  或: https://docs.conda.io/en/latest/miniconda.html"
        
        read -p "是否已安装 Conda? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
}

# 创建 Python 环境
create_env() {
    print_header "创建 Python 环境"
    
    local env_name="digital-human"
    
    # 检查环境是否已存在
    if conda env list | grep -q "^$env_name "; then
        print_warning "环境 '$env_name' 已存在"
        read -p "是否删除并重建? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env remove -n $env_name -y
        else
            print_step "使用现有环境"
            return 0
        fi
    fi
    
    print_step "创建 Python 3.10 环境..."
    conda create -n $env_name python=3.10 -y
    
    print_step "环境创建完成"
}

# 激活环境
activate_env() {
    print_header "激活环境"
    
    # 初始化 conda
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate digital-human
    
    print_step "已激活 digital-human 环境"
}

# 安装 PyTorch (MPS 版本)
install_pytorch() {
    print_header "安装 PyTorch (MPS 版本)"
    
    # 检查是否已安装
    if python -c "import torch; print(torch.__version__)" 2>/dev/null; then
        print_warning "PyTorch 已安装"
        read -p "是否重新安装? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            return 0
        fi
    fi
    
    # 安装 PyTorch (Apple Silicon 版本)
    print_step "安装 PyTorch..."
    pip install torch torchvision torchaudio
    
    # 验证 MPS
    print_step "验证 MPS 支持..."
    python -c "
import torch
print(f'PyTorch 版本: {torch.__version__}')
print(f'MPS 可用: {torch.backends.mps.is_available()}')
print(f'MPS 构建: {torch.backends.mps.is_built()}')
if torch.backends.mps.is_available():
    x = torch.randn(3, 3).to('mps')
    print('MPS 测试: 成功')
else:
    print('警告: MPS 不可用，将使用 CPU')
"
    
    print_step "PyTorch 安装完成"
}

# 安装项目依赖
install_dependencies() {
    print_header "安装项目依赖"
    
    local req_file="$PROJECT_DIR/requirements.txt"
    
    if [[ -f "$req_file" ]]; then
        print_step "从 requirements.txt 安装..."
        pip install -r "$req_file"
    else
        print_warning "requirements.txt 不存在，安装基础依赖..."
        pip install \
            opencv-python \
            pillow \
            tqdm \
            flask \
            edge-tts \
            librosa \
            soundfile \
            scipy \
            numpy \
            moviepy
    fi
    
    print_step "依赖安装完成"
}

# 安装 FFmpeg
install_ffmpeg() {
    print_header "安装 FFmpeg"
    
    if command_exists ffmpeg; then
        print_step "FFmpeg 已安装"
        ffmpeg -version | head -n 1
    else
        print_step "通过 Homebrew 安装 FFmpeg..."
        brew install ffmpeg
    fi
}

# 克隆 Wav2Lip
clone_wav2lip() {
    print_header "克隆 Wav2Lip"
    
    local wav2lip_dir="$PROJECT_DIR/Wav2Lip"
    
    if [[ -d "$wav2lip_dir" ]]; then
        print_warning "Wav2Lip 目录已存在"
    else
        print_step "克隆 Wav2Lip 仓库..."
        git clone https://github.com/Rudrabha/Wav2Lip.git "$wav2lip_dir"
    fi
    
    # 安装 Wav2Lip 依赖
    if [[ -f "$wav2lip_dir/requirements.txt" ]]; then
        print_step "安装 Wav2Lip 依赖..."
        pip install -r "$wav2lip_dir/requirements.txt" || true
    fi
}

# 克隆 GPT-SoVITS
clone_gptsovits() {
    print_header "克隆 GPT-SoVITS"
    
    local gpt_dir="$PROJECT_DIR/GPT-SoVITS"
    
    if [[ -d "$gpt_dir" ]]; then
        print_warning "GPT-SoVITS 目录已存在"
    else
        print_step "克隆 GPT-SoVITS 仓库..."
        git clone https://github.com/RVC-Boss/GPT-SoVITS.git "$gpt_dir"
    fi
    
    # 安装 GPT-SoVITS 依赖
    if [[ -f "$gpt_dir/requirements.txt" ]]; then
        print_step "安装 GPT-SoVITS 依赖..."
        pip install -r "$gpt_dir/requirements.txt" || true
    fi
}

# 下载模型
download_models() {
    print_header "下载预训练模型"
    
    mkdir -p "$MODELS_DIR"
    
    echo "模型下载说明:"
    echo ""
    echo "1. Wav2Lip 模型:"
    echo "   下载地址: https://github.com/Rudrabha/Wav2Lip#getting-the-weights"
    echo "   需要下载: wav2lip_gan.pth"
    echo "   放置位置: $MODELS_DIR/wav2lip_gan.pth"
    echo ""
    echo "2. GPT-SoVITS 模型:"
    echo "   下载地址: https://huggingface.co/lj1995/GPT-SoVITS"
    echo "   需要下载:"
    echo "     - s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt"
    echo "     - s2D488k.pth"
    echo "     - s2G488k.pth"
    echo ""
    
    read -p "是否现在下载模型? (需要手动下载) (y/n) " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "请在浏览器中下载上述模型文件，然后放到 $MODELS_DIR 目录"
        open "https://github.com/Rudrabha/Wav2Lip#getting-the-weights"
        open "https://huggingface.co/lj1995/GPT-SoVITS"
    fi
}

# 创建目录结构
create_directories() {
    print_header "创建目录结构"
    
    mkdir -p "$MODELS_DIR"
    mkdir -p "$DATA_DIR/anchor"
    mkdir -p "$DATA_DIR/audio"
    mkdir -p "$DATA_DIR/output"
    mkdir -p "$PROJECT_DIR/logs"
    
    print_step "目录结构创建完成"
    echo ""
    tree "$PROJECT_DIR" -L 2 2>/dev/null || ls -la "$PROJECT_DIR"
}

# 验证安装
verify_installation() {
    print_header "验证安装"
    
    python "$PROJECT_DIR/check_env.py"
}

# 打印使用说明
print_usage() {
    print_header "安装完成！"
    
    echo -e "${GREEN}下一步:${NC}"
    echo ""
    echo "1. 激活环境:"
    echo "   conda activate digital-human"
    echo ""
    echo "2. 下载模型 (如果还没下载):"
    echo "   - Wav2Lip: https://github.com/Rudrabha/Wav2Lip#getting-the-weights"
    echo "   - GPT-SoVITS: https://huggingface.co/lj1995/GPT-SoVITS"
    echo ""
    echo "3. 验证环境:"
    echo "   python check_env.py"
    echo ""
    echo "4. 启动服务:"
    echo "   python server.py"
    echo ""
    echo "5. 测试 API:"
    echo "   python client.py"
    echo ""
    echo -e "${YELLOW}注意事项:${NC}"
    echo "- 首次运行需要下载模型，请确保网络畅通"
    echo "- MPS 加速需要 macOS 12.3+ 和 M1/M2/M3 芯片"
    echo "- 如遇问题，请检查 check_env.py 的输出"
    echo ""
}

# 主函数
main() {
    print_header "🍎 Mac M1 数字人项目部署"
    
    echo "此脚本将安装以下组件:"
    echo "  - Python 3.10 环境 (Conda)"
    echo "  - PyTorch (MPS 版本)"
    echo "  - FFmpeg"
    echo "  - Wav2Lip"
    echo "  - GPT-SoVITS"
    echo "  - 其他依赖"
    echo ""
    
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "已取消"
        exit 0
    fi
    
    # 执行安装步骤
    check_apple_silicon
    setup_homebrew
    setup_conda
    create_env
    activate_env
    install_pytorch
    install_dependencies
    install_ffmpeg
    create_directories
    clone_wav2lip
    clone_gptsovits
    download_models
    verify_installation
    print_usage
}

# 运行
main "$@"