FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# Các biến môi trường tối ưu
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0" \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

WORKDIR /workspace/MASt3R-SLAM

# Cài đặt system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    git \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libgl1-mesa-glx \
    libegl1-mesa-dev \
    libglib2.0-0 \
    libglfw3-dev \
    libgles2-mesa-dev \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt Pip riêng cho Python 3.11
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Cài đặt PyTorch CUDA 12.4
RUN pip install --no-cache-dir \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

# Cài đặt các thư viện bổ trợ trước để tận dụng Docker Cache
RUN pip install --no-cache-dir plyfile tqdm scipy opencv-python==4.10.0.84

# Copy source (Đảm bảo .git cũng được copy nếu bạn cần build submodules)
COPY . .

# Cài đặt submodules và project chính
# --no-build-isolation rất quan trọng để nó dùng đúng Torch đã cài ở trên
RUN pip install --no-build-isolation -e thirdparty/mast3r && \
    pip install --no-build-isolation -e thirdparty/in3d && \
    pip install --no-build-isolation -e .

# Cài đặt gsplat (Sẽ mất thời gian vì nó compile CUDA kernels)
RUN pip install gsplat

RUN mkdir -p checkpoints logs datasets

# Cấu hình để ModernGL có thể chạy headless (quan trọng cho Cloud)
ENV PYOPENGL_PLATFORM=egl
ENV MESA_GL_VERSION_OVERRIDE=4.1
CMD ["python", "main.py", "--help"]