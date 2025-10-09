# 基于 PyTorch CUDA 镜像
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# 接受代理参数
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY

# 设置代理环境变量（如果提供了代理参数）
ENV HTTP_PROXY=${HTTP_PROXY}
ENV HTTPS_PROXY=${HTTPS_PROXY}
ENV NO_PROXY=${NO_PROXY}

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV LC_ALL=zh_CN.UTF-8
ENV LANGUAGE=zh_CN.UTF-8
ENV LANG=zh_CN.UTF-8
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    locales \
    git \
    wget \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/*

# 配置中文语言环境
RUN locale-gen zh_CN.UTF-8

# 复制 requirements.txt 并安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目文件
COPY . .

# 设置字体路径（如果需要中文字体支持）
ENV FONT_PATH=/app/font

# 暴露端口（如果有 web 服务或 tensorboard）
EXPOSE 6006 8888

# 默认命令
CMD ["bash"]