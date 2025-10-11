#!/bin/bash

echo "Stock RL Docker 构建脚本"
echo "========================"

# 设置代理参数
PROXY_ARGS=""
[ -n "$HTTP_PROXY" ] && PROXY_ARGS="$PROXY_ARGS --build-arg HTTP_PROXY=$HTTP_PROXY --build-arg http_proxy=$HTTP_PROXY"
[ -n "$HTTPS_PROXY" ] && PROXY_ARGS="$PROXY_ARGS --build-arg HTTPS_PROXY=$HTTPS_PROXY --build-arg https_proxy=$HTTPS_PROXY"
[ -n "$NO_PROXY" ] && PROXY_ARGS="$PROXY_ARGS --build-arg NO_PROXY=$NO_PROXY --build-arg no_proxy=$NO_PROXY"

echo "请选择硬件支持类型:"
echo "1) GPU 版本 (CUDA)"
echo "2) CPU 版本"
read -p "请输入选择 (1-2): " hw_choice

echo $PROXY_ARGS
echo "============================"

case $hw_choice in
    1)
        echo "构建 GPU 版本镜像..."
        docker build $PROXY_ARGS -t stock-rl:gpu .
        ;;
    2)
        echo "构建 CPU 版本镜像..."
        docker build $PROXY_ARGS -f Dockerfile.cpu -t stock-rl:cpu .
        ;;
    *)
        echo "无效选择，退出。"
        exit 1
        ;;
esac

echo "构建完成！可用镜像："
docker images | grep stock-rl

echo ""
echo "运行建议:"
if [ "$hw_choice" = "1" ]; then
    echo "  docker run --gpus all --rm -it stock-rl:gpu"
else
    echo "  docker run --rm -it stock-rl:cpu"
    echo "  或 docker-compose -f docker-compose.cpu.yml up"
fi
